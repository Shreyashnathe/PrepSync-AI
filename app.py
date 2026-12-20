"""PrepSync AI — RAG-Based Personalized Placement Preparation Assistant.

Run locally with:
    python -m streamlit run app.py
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import (
    APP_DESCRIPTION,
    APP_NAME,
    APP_TAGLINE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_HOURS_PER_DAY,
    DEFAULT_PREP_DAYS,
    DEFAULT_TOP_K,
    DIFFICULTY_LEVELS,
    EMBEDDING_MODEL_NAME,
    EXPLANATION_MODES,
    MAX_CHUNK_OVERLAP,
    MAX_CHUNK_SIZE,
    MAX_HOURS_PER_DAY,
    MAX_PREP_DAYS,
    MAX_TOP_K,
    MIN_CHUNK_OVERLAP,
    MIN_CHUNK_SIZE,
    MIN_HOURS_PER_DAY,
    MIN_PREP_DAYS,
    MIN_TOP_K,
    MOCK_INTERVIEW_TYPES,
    PRIVACY_NOTICE,
    QUESTION_CATEGORIES,
    SUGGESTED_STUDY_QUESTIONS,
    get_gemini_model,
    get_google_api_key,
)
from src.document_loader import extract_jd_text, extract_resume_text, ingest_study_materials
from src.embeddings import load_embedding_model
from src.profile_analyzer import (
    analyze_resume_and_jd,
    summarize_jd_for_prompt,
    summarize_profile_for_prompt,
)
from src.question_generator import (
    evaluate_mock_answer,
    generate_interview_questions,
    generate_mock_question,
)
from src.rag_chain import answer_study_question, get_llm
from src.roadmap_generator import generate_preparation_roadmap
from src.skill_analyzer import analyze_skill_gap, analyze_skill_gap_deterministic
from src.text_splitter import split_documents
from src.utils import (
    build_answer_markdown_export,
    compute_files_signature,
    compute_text_signature,
    get_friendly_error_message,
    is_valid_api_key,
    questions_to_markdown,
    roadmap_to_csv,
    roadmap_to_markdown,
)
from src.vector_store import create_vector_store, retrieve_relevant_chunks

st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading local embedding model (first run may take a moment)...")
def get_cached_embeddings(model_name: str = EMBEDDING_MODEL_NAME) -> Any:
    """Cache the local Hugging Face embedding model across Streamlit reruns."""
    return load_embedding_model(model_name=model_name)


def init_session_state() -> None:
    """Initialize all session-scoped state keys cleanly (isolated per user session)."""
    defaults: dict[str, Any] = {
        "company_name": "",
        "job_role": "",
        "prep_days": DEFAULT_PREP_DAYS,
        "hours_per_day": DEFAULT_HOURS_PER_DAY,
        "resume_analysis": None,
        "jd_analysis": None,
        "skill_gap": None,
        "profile_signature": None,
        "roadmap": None,
        "roadmap_signature": None,
        "interview_questions": [],
        "questions_meta": None,
        "vector_store": None,
        "study_chunks": [],
        "study_sources": [],
        "study_pages": 0,
        "study_signature": None,
        "chat_messages": [],
        "pending_study_prompt": None,
        "mock_history": [],
        "mock_current_q": None,
        "mock_current_type": MOCK_INTERVIEW_TYPES[0],
        "mock_last_feedback": None,
        "upload_reset_counter": 0,
        "jd_pasted_text": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def invalidate_dependent_outputs() -> None:
    """Invalidate downstream plans/questions/mock state when resume or JD changes."""
    st.session_state.roadmap = None
    st.session_state.roadmap_signature = None
    st.session_state.interview_questions = []
    st.session_state.questions_meta = None
    st.session_state.mock_history = []
    st.session_state.mock_current_q = None
    st.session_state.mock_last_feedback = None


def reset_application() -> None:
    """Clear all uploaded data, analyses, FAISS index, chat history, and mock state."""
    keys_to_keep = {"upload_reset_counter"}
    next_counter = st.session_state.get("upload_reset_counter", 0) + 1
    for key in list(st.session_state.keys()):
        if key not in keys_to_keep:
            del st.session_state[key]
    st.session_state.upload_reset_counter = next_counter
    init_session_state()


def _parse_csv_skills(text: str) -> list[str]:
    """Parse comma-separated skill edits entered by the student."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in (text or "").split(","):
        val = item.strip()
        if val and val.lower() not in seen:
            cleaned.append(val)
            seen.add(val.lower())
    return cleaned


def _require_api_key() -> str | None:
    """Return a valid API key or display a helpful configuration warning."""
    key = get_google_api_key()
    if not is_valid_api_key(key):
        st.warning(
            "Google Gemini API key is missing. Copy `.env.example` to `.env`, set "
            "`GOOGLE_API_KEY`, and restart the app.",
            icon=":material/key:",
        )
        return None
    return key


def run_profile_analysis(
    company_name: str,
    job_role: str,
    resume_file: Any,
    jd_file: Any,
    jd_pasted: str,
) -> None:
    """Extract resume & JD in parallel and compute deterministic skill gap + advice."""
    api_key = _require_api_key()
    if not api_key:
        return

    if resume_file is None:
        st.sidebar.warning("Upload a student resume (PDF or TXT) first.")
        return

    if jd_file is None and not (jd_pasted or "").strip():
        st.sidebar.warning("Upload a job description file or paste the JD text.")
        return

    sig = compute_files_signature(
        [resume_file, jd_file],
        company_name.strip(),
        job_role.strip(),
        (jd_pasted or "").strip(),
    )
    if st.session_state.profile_signature == sig and st.session_state.resume_analysis is not None:
        st.sidebar.info("Profile analysis is already up to date for these inputs.")
        return

    with st.status("Analyzing resume and job description...", expanded=True) as status:
        try:
            st.write("1. Extracting text (redacting resume contact identifiers)...")
            resume_text = extract_resume_text(resume_file, redact_pii=True)
            jd_text = extract_jd_text(uploaded_file=jd_file, pasted_text=jd_pasted)

            st.write("2. Running parallel structured extraction (RunnableParallel + Gemini)...")
            llm = get_llm(api_key=api_key, model_name=get_gemini_model())
            resume_analysis, jd_analysis = analyze_resume_and_jd(
                resume_text=resume_text,
                jd_text=jd_text,
                llm=llm,
                company_name=company_name,
                job_role=job_role,
            )

            st.write("3. Computing deterministic skill coverage and actionable recommendations...")
            skill_gap = analyze_skill_gap(resume_analysis, jd_analysis, llm=llm)

            st.session_state.resume_analysis = resume_analysis
            st.session_state.jd_analysis = jd_analysis
            st.session_state.skill_gap = skill_gap
            st.session_state.profile_signature = sig
            if not st.session_state.company_name and jd_analysis.company_name:
                st.session_state.company_name = jd_analysis.company_name
            if not st.session_state.job_role and jd_analysis.job_title:
                st.session_state.job_role = jd_analysis.job_title
            invalidate_dependent_outputs()

            status.update(label="Profile & skill gap analysis complete", state="complete")
        except Exception as exc:
            status.update(label="Analysis failed", state="error")
            st.sidebar.error(get_friendly_error_message(exc))


def process_study_materials(
    study_files: list[Any],
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    """Ingest, chunk, embed locally, and index uploaded study materials in FAISS."""
    if not study_files:
        st.sidebar.warning("Upload at least one PDF, TXT, or Markdown study document.")
        return

    if chunk_overlap >= chunk_size:
        st.sidebar.error("Chunk overlap must be smaller than chunk size.")
        return

    sig = compute_files_signature(study_files, chunk_size, chunk_overlap)
    if st.session_state.vector_store is not None and st.session_state.study_signature == sig:
        st.sidebar.info("These exact study materials are already indexed.")
        return

    with st.status("Indexing study materials into FAISS...", expanded=True) as status:
        st.write("1. Loading study documents...")
        load_result = ingest_study_materials(study_files)
        for err in load_result.errors:
            st.warning(err, icon=":material/warning:")

        if not load_result.documents:
            status.update(label="No readable study materials found", state="error")
            st.sidebar.error("Could not extract readable text from uploaded study files.")
            return

        st.write(f"2. Splitting text into chunks (size={chunk_size}, overlap={chunk_overlap})...")
        try:
            chunks = split_documents(
                load_result.documents,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            if not chunks:
                raise ValueError("Uploaded study files produced no non-empty chunks.")
        except Exception as exc:
            status.update(label="Text splitting failed", state="error")
            st.sidebar.error(get_friendly_error_message(exc))
            return

        st.write(f"3. Generating local embeddings with `{EMBEDDING_MODEL_NAME}`...")
        try:
            embeddings = get_cached_embeddings(EMBEDDING_MODEL_NAME)
        except Exception as exc:
            status.update(label="Embedding model failed to load", state="error")
            st.sidebar.error(get_friendly_error_message(exc))
            return

        st.write("4. Building in-memory FAISS vector index...")
        try:
            vector_store = create_vector_store(chunks, embeddings)
        except Exception as exc:
            status.update(label="FAISS indexing failed", state="error")
            st.sidebar.error(get_friendly_error_message(exc))
            return

        st.session_state.vector_store = vector_store
        st.session_state.study_chunks = chunks
        st.session_state.study_sources = load_result.loaded_sources
        st.session_state.study_pages = load_result.total_pages
        st.session_state.study_signature = sig
        st.session_state.chat_messages = []
        st.session_state.pending_study_prompt = None

        status.update(
            label=f"Indexed {len(load_result.loaded_sources)} file(s), {len(chunks)} chunks",
            state="complete",
        )


def render_sidebar() -> tuple[int, int, int]:
    """Render sidebar inputs and return (chunk_size, chunk_overlap, top_k)."""
    suffix = st.session_state.upload_reset_counter
    with st.sidebar:
        st.markdown(f"## :material/school: {APP_NAME}")
        st.caption(APP_TAGLINE)

        api_ready = is_valid_api_key(get_google_api_key())
        if api_ready:
            st.badge(f"Gemini ready · {get_gemini_model()}", icon=":material/check_circle:", color="green")
        else:
            st.badge("API key missing", icon=":material/key_off:", color="orange")

        with st.expander("Privacy notice", icon=":material/shield:"):
            st.caption(PRIVACY_NOTICE)

        st.markdown("#### Target role")
        company_name = st.text_input(
            "Company name",
            value=st.session_state.company_name,
            placeholder="e.g., Infosys, TCS, Acme Cloud",
        )
        job_role = st.text_input(
            "Job role",
            value=st.session_state.job_role,
            placeholder="e.g., Software Engineer / Backend Intern",
        )
        st.session_state.company_name = company_name
        st.session_state.job_role = job_role

        c_days, c_hrs = st.columns(2)
        prep_days = c_days.number_input(
            "Prep days",
            min_value=MIN_PREP_DAYS,
            max_value=MAX_PREP_DAYS,
            value=int(st.session_state.prep_days),
            step=1,
        )
        hours_per_day = c_hrs.number_input(
            "Hours / day",
            min_value=MIN_HOURS_PER_DAY,
            max_value=MAX_HOURS_PER_DAY,
            value=float(st.session_state.hours_per_day),
            step=0.5,
        )
        st.session_state.prep_days = int(prep_days)
        st.session_state.hours_per_day = float(hours_per_day)

        st.markdown("#### Documents")
        resume_file = st.file_uploader(
            "Student resume (PDF, TXT)",
            type=["pdf", "txt"],
            accept_multiple_files=False,
            key=f"resume_uploader_{suffix}",
        )

        jd_mode = st.segmented_control(
            "Job description input",
            options=["Upload", "Paste"],
            default="Paste",
            key=f"jd_mode_{suffix}",
        )
        jd_file = None
        jd_pasted = ""
        if jd_mode == "Upload":
            jd_file = st.file_uploader(
                "Job description file (PDF, TXT, MD)",
                type=["pdf", "txt", "md"],
                accept_multiple_files=False,
                key=f"jd_uploader_{suffix}",
            )
        else:
            jd_pasted = st.text_area(
                "Paste job description",
                value=st.session_state.jd_pasted_text,
                height=110,
                placeholder="Paste the complete job description here...",
                key=f"jd_text_{suffix}",
            )
            st.session_state.jd_pasted_text = jd_pasted

        if st.button(
            "Analyze profile",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
        ):
            run_profile_analysis(company_name, job_role, resume_file, jd_file, jd_pasted)

        st.space("small")
        study_files = st.file_uploader(
            "Study materials (optional, PDF/TXT/MD)",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            help="Upload notes, DBMS/OS/DSA guides, or past interview experiences for RAG.",
            key=f"study_uploader_{suffix}",
        )

        with st.expander("RAG chunking & retrieval", icon=":material/tune:"):
            chunk_size = st.slider(
                "Chunk size (chars)",
                min_value=MIN_CHUNK_SIZE,
                max_value=MAX_CHUNK_SIZE,
                value=DEFAULT_CHUNK_SIZE,
                step=100,
            )
            max_overlap = min(MAX_CHUNK_OVERLAP, chunk_size - 50)
            chunk_overlap = st.slider(
                "Chunk overlap (chars)",
                min_value=MIN_CHUNK_OVERLAP,
                max_value=max_overlap,
                value=min(DEFAULT_CHUNK_OVERLAP, max_overlap),
                step=50,
            )
            top_k = st.slider(
                "Top-k retrieved chunks",
                min_value=MIN_TOP_K,
                max_value=MAX_TOP_K,
                value=DEFAULT_TOP_K,
            )

        if st.button(
            "Process study materials",
            icon=":material/library_add:",
            width="stretch",
        ):
            process_study_materials(study_files, chunk_size, chunk_overlap)

        st.space("small")
        st.markdown("#### Status")
        profile_badge = (
            ":green-badge[Profile analyzed]"
            if st.session_state.resume_analysis is not None
            else ":gray-badge[Profile pending]"
        )
        kb_badge = (
            f":blue-badge[Study KB: {len(st.session_state.study_chunks)} chunks]"
            if st.session_state.vector_store is not None
            else ":gray-badge[Study KB empty]"
        )
        st.markdown(f"{profile_badge}  {kb_badge}")

        if st.button(
            "Reset application",
            icon=":material/restart_alt:",
            width="stretch",
        ):
            reset_application()
            st.rerun()

    return chunk_size, chunk_overlap, top_k


def render_dashboard_tab() -> None:
    """Page 1: Honest placement readiness dashboard (no fabricated pre-analysis metrics)."""
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap
    total_hours = st.session_state.prep_days * st.session_state.hours_per_day

    company_display = (
        (jd.company_name if jd and jd.company_name else "")
        or st.session_state.company_name
        or "Not set"
    )
    role_display = (
        (jd.job_title if jd and jd.job_title else "")
        or st.session_state.job_role
        or "Not set"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Target company", company_display)
    c2.metric("Target role", role_display)
    c3.metric("Prep time available", f"{total_hours:.1f} hrs", f"{st.session_state.prep_days}d × {st.session_state.hours_per_day:.1f}h")
    c4.metric("Study docs indexed", len(st.session_state.study_sources))

    st.space("small")

    m1, m2, m3, m4 = st.columns(4)
    if gap is not None:
        cov_display = (
            f"{gap.required_skill_coverage:.1f}%"
            if gap.required_skill_coverage is not None
            else "Unavailable"
        )
        m1.metric("Required skill coverage", cov_display)
        m2.metric("Matched required skills", len(gap.matched_required_skills))
        m3.metric("Missing / unverified", len(gap.missing_required_skills))
        m4.metric("Roadmap status", "Generated" if st.session_state.roadmap else "Not generated")
    else:
        m1.metric("Required skill coverage", "—")
        m2.metric("Matched required skills", "—")
        m3.metric("Missing / unverified", "—")
        m4.metric("Status", "Awaiting analysis")

    if gap is None:
        with st.container(border=True):
            st.markdown("### Get started with PrepSync AI")
            st.write(
                "No analysis has been run yet. Follow these steps in the sidebar to personalize "
                "your placement preparation:"
            )
            g1, g2, g3 = st.columns(3)
            with g1:
                st.markdown("**1. Target & documents**  \nEnter company/role, upload your resume, and add the job description.")
            with g2:
                st.markdown("**2. Analyze profile**  \nExtract structured skills in parallel and compute exact required skill coverage.")
            with g3:
                st.markdown("**3. Plan & study**  \nGenerate a time-bound roadmap, practice questions, and ask your study notes via RAG.")
        return

    st.caption(
        "Note: Required skill coverage measures documented skills evidenced in your resume versus "
        "mandatory JD requirements. It is NOT an ATS score, hiring probability, or guarantee of selection."
    )

    if st.session_state.roadmap is None:
        next_action = "Open the **Preparation Roadmap** tab to build your realistic day-wise study schedule."
    elif not st.session_state.interview_questions:
        next_action = "Open the **Interview Questions** tab to generate role- and project-specific practice Q&As."
    elif st.session_state.vector_store is None:
        next_action = "Upload notes in the sidebar and click **Process study materials** to unlock the RAG Study Assistant."
    else:
        next_action = "Use the **AI Study Assistant** or **Mock Interview** tabs to revise and test yourself."

    st.info(f"**Recommended next action:** {next_action}", icon=":material/arrow_forward:")

    if st.session_state.study_sources:
        with st.expander("Indexed study material files", icon=":material/folder_open:"):
            for src in st.session_state.study_sources:
                st.write(f"- `{src}`")


def render_analysis_tab() -> None:
    """Page 2: Structured Resume & JD extraction, review/edit controls, and skill gap analysis."""
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    if resume is None or jd is None or gap is None:
        with st.container(border=True):
            st.markdown("### Resume & Job Description Analysis")
            st.write(
                "Upload your resume and provide a job description in the sidebar, then click "
                "**Analyze profile** to inspect structured requirements and documented skill coverage."
            )
        return

    # Skill Coverage Summary
    with st.container(border=True):
        st.markdown("### Documented Skill Coverage")
        col_a, col_b = st.columns(2)
        with col_a:
            if gap.required_skill_coverage is not None:
                st.markdown(
                    f"**Required skills:** {len(gap.matched_required_skills)} / {gap.total_required_skills} matched "
                    f"(**{gap.required_skill_coverage:.1f}%**)"
                )
                st.progress(min(1.0, gap.required_skill_coverage / 100.0))
            else:
                st.warning("Required skill coverage is unavailable (no mandatory skills detected in JD).")
        with col_b:
            if gap.preferred_skill_coverage is not None:
                st.markdown(
                    f"**Preferred skills:** {len(gap.matched_preferred_skills)} / {gap.total_preferred_skills} matched "
                    f"(**{gap.preferred_skill_coverage:.1f}%**)"
                )
                st.progress(min(1.0, gap.preferred_skill_coverage / 100.0))
            else:
                st.caption("No separate preferred skills identified in the job description.")

        st.caption(
            "Formula: `(Matched required skills / Total required skills) × 100`. "
            "Missing skills are items **not evidenced in the resume**, not proof you lack them. "
            "This is NOT an ATS score or hiring probability."
        )

    # Skill Breakdown
    s1, s2 = st.columns(2)
    with s1:
        with st.container(border=True):
            st.markdown("#### :material/check_circle: Matched required skills")
            st.write(", ".join(f"`{s}`" for s in gap.matched_required_skills) if gap.matched_required_skills else "_None identified yet_")
            st.markdown("#### :material/stars: Matched preferred skills")
            st.write(", ".join(f"`{s}`" for s in gap.matched_preferred_skills) if gap.matched_preferred_skills else "_None identified_")
            st.markdown("#### :material/add_circle: Additional resume skills")
            st.write(", ".join(f"`{s}`" for s in gap.additional_relevant_skills[:20]) if gap.additional_relevant_skills else "_None_")
    with s2:
        with st.container(border=True):
            st.markdown("#### :material/warning: Missing / unverified required skills")
            st.write(", ".join(f"`{s}`" for s in gap.missing_required_skills) if gap.missing_required_skills else "_All identified required skills matched!_")
            st.markdown("#### :material/tune: Partially matched skills")
            st.write(
                ", ".join(f"`{s}`" for s in gap.partially_matched_skills)
                if gap.partially_matched_skills
                else "_None_"
            )
            st.caption("Partially matched skills are conservatively counted as unverified until confirmed.")
            st.markdown("#### :material/lightbulb: Missing / unverified preferred skills")
            st.write(", ".join(f"`{s}`" for s in gap.missing_preferred_skills) if gap.missing_preferred_skills else "_None_")

    # Strengths & Actionable Recommendations
    if gap.strengths or gap.preparation_priorities or gap.actionable_recommendations:
        r1, r2 = st.columns(2)
        with r1:
            with st.container(border=True):
                st.markdown("#### Relevant strengths")
                for item in gap.strengths:
                    st.write(f"- {item}")
                if gap.recommended_topics:
                    st.markdown("#### Recommended technical topics")
                    for topic in gap.recommended_topics:
                        st.write(f"- {topic}")
        with r2:
            with st.container(border=True):
                st.markdown("#### Preparation priorities")
                for idx, item in enumerate(gap.preparation_priorities, start=1):
                    st.write(f"{idx}. {item}")
                if gap.actionable_recommendations:
                    st.markdown("#### Actionable recommendations")
                    for item in gap.actionable_recommendations:
                        st.write(f"- {item}")

    # Allow student review and correction of extracted skills before planning
    with st.expander("Review & correct extracted skills", icon=":material/edit:"):
        st.caption(
            "Fix any skill extraction mistake before generating your roadmap. Updating skills "
            "recomputes coverage deterministically in Python and clears outdated roadmaps/questions."
        )
        edited_resume_skills = st.text_area(
            "Resume technical skills (comma-separated)",
            value=", ".join(resume.technical_skills),
            height=80,
        )
        edited_required_skills = st.text_area(
            "JD required skills (comma-separated)",
            value=", ".join(jd.required_skills),
            height=80,
        )
        edited_preferred_skills = st.text_area(
            "JD preferred skills (comma-separated)",
            value=", ".join(jd.preferred_skills),
            height=68,
        )
        if st.button("Update & recompute skill gap", icon=":material/refresh:"):
            updated_resume = resume.model_copy(
                update={"technical_skills": _parse_csv_skills(edited_resume_skills)}
            )
            updated_jd = jd.model_copy(
                update={
                    "required_skills": _parse_csv_skills(edited_required_skills),
                    "preferred_skills": _parse_csv_skills(edited_preferred_skills),
                }
            )
            st.session_state.resume_analysis = updated_resume
            st.session_state.jd_analysis = updated_jd
            st.session_state.skill_gap = analyze_skill_gap_deterministic(updated_resume, updated_jd)
            invalidate_dependent_outputs()
            st.success("Skill lists updated and coverage recomputed.")
            st.rerun()

    # Extracted details expanders
    d1, d2 = st.columns(2)
    with d1:
        with st.expander("Extracted resume profile", icon=":material/badge:"):
            if resume.education:
                st.markdown("**Education**")
                for e in resume.education:
                    st.write(f"- {e}")
            if resume.projects:
                st.markdown("**Projects**")
                for p in resume.projects:
                    tech = f" ({', '.join(p.technologies)})" if p.technologies else ""
                    st.write(f"- **{p.name}**{tech}: {p.description}")
            if resume.internships:
                st.markdown("**Internships**")
                for i in resume.internships:
                    st.write(f"- {i}")
            if resume.work_experience:
                st.markdown("**Work experience**")
                for w in resume.work_experience:
                    st.write(f"- {w}")
            if resume.certifications:
                st.markdown("**Certifications**")
                for c in resume.certifications:
                    st.write(f"- {c}")

    with d2:
        with st.expander("Extracted job description requirements", icon=":material/work:"):
            st.write(f"**Company:** {jd.company_name or 'Not specified'}")
            st.write(f"**Role:** {jd.job_title or 'Not specified'}")
            st.write(f"**Experience:** {jd.experience_requirements or 'Not specified'}")
            if jd.responsibilities:
                st.markdown("**Responsibilities**")
                for r in jd.responsibilities:
                    st.write(f"- {r}")
            if jd.required_qualifications:
                st.markdown("**Qualifications**")
                for q in jd.required_qualifications:
                    st.write(f"- {q}")
            if jd.domain_knowledge:
                st.markdown("**Domain knowledge**")
                st.write(", ".join(jd.domain_knowledge))
            if jd.soft_skills:
                st.markdown("**Soft skills**")
                st.write(", ".join(jd.soft_skills))


def render_roadmap_tab() -> None:
    """Page 3: Realistic day-wise preparation roadmap with regeneration & exports."""
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    if resume is None or jd is None or gap is None:
        with st.container(border=True):
            st.markdown("### Personalized Preparation Roadmap")
            st.write("Analyze your resume and job description first to generate a tailored day-wise study plan.")
        return

    days = int(st.session_state.prep_days)
    hours = float(st.session_state.hours_per_day)
    total_budget = days * hours

    st.markdown(
        f"Plan tailored for **{jd.company_name or 'Target Company'} — {jd.job_title or 'Target Role'}** "
        f"using **{days} day(s) × {hours:.1f} hrs/day = {total_budget:.1f} total hrs** "
        "(adjust time anytime in the sidebar and regenerate)."
    )

    btn_label = "Regenerate roadmap" if st.session_state.roadmap else "Generate preparation roadmap"
    if st.button(btn_label, type="primary", icon=":material/calendar_month:"):
        api_key = _require_api_key()
        if api_key:
            with st.spinner("Prioritizing topics and building a realistic day-wise roadmap..."):
                try:
                    llm = get_llm(api_key=api_key, model_name=get_gemini_model())
                    roadmap = generate_preparation_roadmap(
                        resume=resume,
                        jd=jd,
                        skill_gap=gap,
                        available_days=days,
                        hours_per_day=hours,
                        llm=llm,
                        study_material_names=st.session_state.study_sources,
                    )
                    st.session_state.roadmap = roadmap
                    st.session_state.roadmap_signature = compute_text_signature(days, hours)
                    st.success("Preparation roadmap generated.")
                except Exception as exc:
                    st.error(get_friendly_error_message(exc))

    roadmap = st.session_state.roadmap
    if roadmap is None:
        st.caption("Click **Generate preparation roadmap** to create your schedule.")
        return

    if st.session_state.roadmap_signature != compute_text_signature(days, hours):
        st.warning(
            "You changed your available prep days or hours in the sidebar. "
            "Click **Regenerate roadmap** to update the schedule.",
            icon=":material/schedule:",
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Available budget", f"{roadmap.total_available_hours:.1f} hrs")
    c2.metric("Scheduled hours", f"{roadmap.total_scheduled_hours:.1f} hrs")
    c3.metric("Study sessions", len(roadmap.sessions))

    if roadmap.strategy_summary:
        st.write(roadmap.strategy_summary)

    d_md, d_csv = st.columns(2)
    d_md.download_button(
        "Download roadmap (.md)",
        data=roadmap_to_markdown(roadmap),
        file_name="prepsync_roadmap.md",
        mime="text/markdown",
        icon=":material/download:",
        width="stretch",
    )
    d_csv.download_button(
        "Download roadmap (.csv)",
        data=roadmap_to_csv(roadmap),
        file_name="prepsync_roadmap.csv",
        mime="text/csv",
        icon=":material/table_view:",
        width="stretch",
    )

    priority_colors = {"High": "red", "Medium": "orange", "Low": "blue"}
    current_day = None
    for s in roadmap.sessions:
        if s.day != current_day:
            current_day = s.day
            st.markdown(f"#### Day {s.day}")
        color = priority_colors.get(s.priority, "gray")
        with st.container(border=True):
            st.markdown(
                f"**{s.topic}**  :{color}-badge[{s.priority} priority]  "
                f":gray-badge[{s.duration_hours:.1f} hrs]"
            )
            st.write(f"**Objective:** {s.learning_objective}")
            if s.subtopics:
                st.write(f"**Subtopics:** {', '.join(s.subtopics)}")
            if s.practice_activity:
                st.write(f"**Practice:** {s.practice_activity}")
            st.caption(f":material/menu_book: Study material: {s.study_material_ref}")

    if roadmap.deferred_topics:
        with st.expander("Deferred topics (time budget too tight)", icon=":material/low_priority:"):
            st.caption("These topics were deferred to keep your schedule realistic:")
            for t in roadmap.deferred_topics:
                st.write(f"- {t}")


def render_questions_tab() -> None:
    """Page 4: Personalized interview question generator with reveal/hide answers & export."""
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    if resume is None or jd is None or gap is None:
        with st.container(border=True):
            st.markdown("### Personalized Interview Question Generator")
            st.write("Analyze your resume and job description first to generate tailored interview questions.")
        return

    c1, c2, c3 = st.columns([2, 1.5, 1])
    category = c1.selectbox("Question category", options=QUESTION_CATEGORIES)
    difficulty = c2.segmented_control("Difficulty", options=DIFFICULTY_LEVELS, default="Intermediate") or "Intermediate"
    num_q = c3.slider("Count", min_value=2, max_value=15, value=6)

    if st.button("Generate questions", type="primary", icon=":material/quiz:"):
        api_key = _require_api_key()
        if api_key:
            with st.spinner("Generating personalized interview questions..."):
                try:
                    llm = get_llm(api_key=api_key, model_name=get_gemini_model())
                    notes_docs = None
                    if st.session_state.vector_store is not None:
                        query_hint = f"{jd.job_title} {' '.join(jd.required_skills[:5])} interview questions"
                        notes_docs = retrieve_relevant_chunks(st.session_state.vector_store, query_hint, top_k=4)
                    questions = generate_interview_questions(
                        category=category,
                        difficulty=difficulty,
                        num_questions=num_q,
                        resume=resume,
                        jd=jd,
                        skill_gap=gap,
                        llm=llm,
                        notes_docs=notes_docs,
                    )
                    st.session_state.interview_questions = questions
                    st.session_state.questions_meta = (category, difficulty)
                    st.success(f"Generated {len(questions)} tailored question(s).")
                except Exception as exc:
                    st.error(get_friendly_error_message(exc))

    questions = st.session_state.interview_questions
    if not questions:
        st.caption("Configure category, difficulty, and count, then click **Generate questions**.")
        return

    st.download_button(
        "Download questions & answers (.md)",
        data=questions_to_markdown(questions, jd.company_name, jd.job_title),
        file_name="prepsync_interview_questions.md",
        mime="text/markdown",
        icon=":material/download:",
    )

    for idx, q in enumerate(questions, start=1):
        ev_badge = (
            ":green-badge[Documented Previous Question]"
            if q.evidence_type == "Documented Previous Question"
            else ":violet-badge[Predicted Question]"
        )
        with st.container(border=True):
            st.markdown(f"**Q{idx}. {q.question}**")
            st.markdown(
                f"{ev_badge}  :blue-badge[{q.category}]  :orange-badge[{q.difficulty}]  "
                f":gray-badge[{q.topic}]"
            )
            if q.relevance:
                st.caption(f"Why it matters: {q.relevance}")
            with st.expander("Reveal suggested answer", icon=":material/visibility:"):
                st.markdown(q.suggested_answer)
                if q.key_points:
                    st.markdown("**Key points to remember:**")
                    for pt in q.key_points:
                        st.write(f"- {pt}")


def _render_study_sources(sources: list[dict[str, Any]], cited_ids: list[int]) -> None:
    if not sources:
        return
    cited_set = set(cited_ids)
    label = f"Study material sources ({len(sources)} retrieved, {len(cited_set)} cited)"
    with st.expander(label, icon=":material/source:"):
        st.caption("Source IDs come directly from retrieved FAISS chunk metadata — not invented by the LLM.")
        for ref in sources:
            sid = ref["source_id"]
            badge = ":green-badge[Cited by model]" if sid in cited_set else ":gray-badge[Retrieved]"
            page_part = f" · Page {ref['page']}" if ref.get("page") is not None else ""
            with st.container(border=True):
                st.markdown(
                    f"**[Source {sid}]** {badge}  \n"
                    f":material/description: `{ref['source_name']}`{page_part} · `{ref['chunk_id']}`"
                )
                st.caption(ref["content"])


def _render_assistant_chat_entry(msg: dict[str, Any], is_latest: bool, msg_idx: int) -> None:
    st.markdown(msg["content"])

    if msg.get("general_knowledge_note"):
        with st.container(border=True):
            st.markdown(":orange-badge[General knowledge — NOT from uploaded study notes]")
            st.markdown(msg["general_knowledge_note"])

    meta: list[str] = []
    if msg.get("response_time") is not None:
        meta.append(f":material/timer: {msg['response_time']:.2f}s")
    if msg.get("retrieved_count") is not None:
        meta.append(f":material/layers: {msg['retrieved_count']} chunk(s)")
    if msg.get("explanation_mode"):
        meta.append(msg["explanation_mode"])
    if meta:
        st.caption("  ·  ".join(meta))

    if (
        msg.get("standalone_query")
        and msg.get("question")
        and msg["standalone_query"].lower() != msg["question"].lower()
    ):
        st.caption(f":material/search: Rewritten retrieval query: *{msg['standalone_query']}*")

    _render_study_sources(msg.get("sources", []), msg.get("cited_source_ids", []))

    if is_latest and msg.get("question"):
        export_md = build_answer_markdown_export(
            question=msg["question"],
            answer=msg["content"],
            sources=msg.get("sources", []),
            cited_ids=msg.get("cited_source_ids", []),
            general_note=msg.get("general_knowledge_note", ""),
            response_time=msg.get("response_time"),
        )
        st.download_button(
            "Download answer (.md)",
            data=export_md,
            file_name="prepsync_study_answer.md",
            mime="text/markdown",
            icon=":material/download:",
            key=f"dl_study_{msg_idx}",
        )


def render_study_assistant_tab(top_k: int) -> None:
    """Page 5: Personalized RAG study assistant grounded in uploaded study materials."""
    c_mode, c_opt, c_clear = st.columns([2, 1.8, 0.8], vertical_alignment="bottom")
    explanation_mode = c_mode.selectbox("Explanation mode", options=EXPLANATION_MODES, index=0)
    allow_general = c_opt.toggle(
        "Allow general-knowledge supplement",
        value=False,
        help="When uploaded notes lack sufficient info, show a separate uncited general-knowledge section.",
    )
    if c_clear.button(
        "Clear chat",
        icon=":material/delete_outline:",
        width="stretch",
        disabled=not st.session_state.chat_messages,
    ):
        st.session_state.chat_messages = []
        st.session_state.pending_study_prompt = None
        st.rerun()

    kb_ready = st.session_state.vector_store is not None
    if not kb_ready and not allow_general:
        with st.container(border=True):
            st.markdown("### Upload study materials to start document-grounded RAG chat")
            st.write(
                "Upload PDF, TXT, or Markdown notes in the sidebar and click **Process study materials**. "
                "Or enable **Allow general-knowledge supplement** above for uncited study help."
            )

    if not st.session_state.chat_messages and (kb_ready or allow_general):
        st.markdown("#### Quick prompts")
        picked = st.pills(
            "Starter study prompts",
            options=SUGGESTED_STUDY_QUESTIONS,
            label_visibility="collapsed",
        )
        if picked:
            st.session_state.pending_study_prompt = picked
            st.rerun()

    total_msgs = len(st.session_state.chat_messages)
    for idx, msg in enumerate(st.session_state.chat_messages):
        avatar = ":material/person:" if msg["role"] == "user" else ":material/smart_toy:"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_assistant_chat_entry(msg, is_latest=(idx == total_msgs - 1), msg_idx=idx)

    chat_disabled = not kb_ready and not allow_general
    prompt = st.chat_input(
        "Ask about your study materials for this target role...",
        disabled=chat_disabled,
    )
    if st.session_state.pending_study_prompt:
        prompt = st.session_state.pending_study_prompt
        st.session_state.pending_study_prompt = None

    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            api_key = _require_api_key()
            if not api_key:
                return
            with st.spinner("Retrieving relevant notes and generating personalized answer..."):
                try:
                    llm = get_llm(api_key=api_key, model_name=get_gemini_model())
                    resume = st.session_state.resume_analysis
                    jd = st.session_state.jd_analysis
                    company = (jd.company_name if jd else "") or st.session_state.company_name
                    role = (jd.job_title if jd else "") or st.session_state.job_role
                    profile_summary = summarize_profile_for_prompt(resume) if resume else ""
                    jd_summary = summarize_jd_for_prompt(jd) if jd else ""

                    response = answer_study_question(
                        question=prompt,
                        vector_store=st.session_state.vector_store,
                        llm=llm,
                        top_k=top_k,
                        chat_history=st.session_state.chat_messages[:-1],
                        explanation_mode=explanation_mode,
                        company_name=company,
                        job_role=role,
                        profile_summary=profile_summary,
                        jd_summary=jd_summary,
                        allow_general_knowledge=allow_general,
                    )
                    assistant_msg = {
                        "role": "assistant",
                        "content": response.answer,
                        "general_knowledge_note": response.general_knowledge_note,
                        "question": prompt,
                        "sources": response.sources,
                        "cited_source_ids": response.cited_source_ids,
                        "retrieved_count": response.retrieved_count,
                        "response_time": response.response_time,
                        "standalone_query": response.standalone_query,
                        "explanation_mode": response.explanation_mode,
                    }
                    st.session_state.chat_messages.append(assistant_msg)
                    _render_assistant_chat_entry(
                        assistant_msg,
                        is_latest=True,
                        msg_idx=len(st.session_state.chat_messages) - 1,
                    )
                except Exception as exc:
                    err_text = get_friendly_error_message(exc)
                    st.error(err_text, icon=":material/error:")
                    st.session_state.chat_messages.append({"role": "assistant", "content": err_text})


def render_mock_interview_tab() -> None:
    """Page 6: Optional lightweight text-based mock interview with structured feedback."""
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    if resume is None or jd is None or gap is None:
        with st.container(border=True):
            st.markdown("### AI Mock Interview (Optional Practice)")
            st.write("Analyze your resume and job description first to start a personalized text-based mock interview.")
        return

    st.caption(
        "All evaluations and scores below are AI-generated practice assessments to help you prepare — "
        "NOT actual hiring evaluations."
    )

    c_type, c_btn = st.columns([2, 1], vertical_alignment="bottom")
    interview_type = c_type.selectbox("Interview type", options=MOCK_INTERVIEW_TYPES)
    start_label = "Next question" if st.session_state.mock_current_q else "Start mock interview"

    if c_btn.button(start_label, type="primary", icon=":material/play_arrow:", width="stretch"):
        api_key = _require_api_key()
        if api_key:
            with st.spinner("Preparing mock interview question..."):
                try:
                    llm = get_llm(api_key=api_key, model_name=get_gemini_model())
                    asked = [item["question"] for item in st.session_state.mock_history]
                    if st.session_state.mock_current_q:
                        asked.append(st.session_state.mock_current_q.question)
                    q = generate_mock_question(
                        interview_type=interview_type,
                        resume=resume,
                        jd=jd,
                        skill_gap=gap,
                        asked_questions=asked,
                        llm=llm,
                    )
                    st.session_state.mock_current_q = q
                    st.session_state.mock_current_type = interview_type
                    st.session_state.mock_last_feedback = None
                except Exception as exc:
                    st.error(get_friendly_error_message(exc))

    current_q = st.session_state.mock_current_q
    if current_q is not None:
        with st.container(border=True):
            st.markdown(f":blue-badge[{current_q.category}]  :gray-badge[{current_q.topic}]")
            st.markdown(f"#### {current_q.question}")
            if current_q.hint:
                with st.expander("Show hint", icon=":material/lightbulb:"):
                    st.caption(current_q.hint)

        with st.form("mock_answer_form", clear_on_submit=False):
            student_answer = st.text_area(
                "Your written answer",
                height=140,
                placeholder="Write how you would answer this question in an interview...",
            )
            submitted = st.form_submit_button("Submit answer for feedback", icon=":material/send:")

        if submitted:
            api_key = _require_api_key()
            if api_key:
                with st.spinner("Evaluating your answer..."):
                    try:
                        llm = get_llm(api_key=api_key, model_name=get_gemini_model())
                        feedback = evaluate_mock_answer(
                            interview_type=st.session_state.mock_current_type,
                            question=current_q.question,
                            student_answer=student_answer,
                            jd=jd,
                            llm=llm,
                        )
                        st.session_state.mock_last_feedback = feedback
                        st.session_state.mock_history.append(
                            {
                                "question": current_q.question,
                                "category": current_q.category,
                                "answer": student_answer.strip(),
                                "feedback": feedback,
                            }
                        )
                    except Exception as exc:
                        st.error(get_friendly_error_message(exc))

    fb = st.session_state.mock_last_feedback
    if fb is not None:
        with st.container(border=True):
            st.markdown(
                f"#### Feedback  :violet-badge[Practice assessment: {fb.practice_score}/10]"
            )
            f1, f2, f3 = st.columns(3)
            f1.markdown(f"**Technical correctness**  \n{fb.technical_correctness}")
            f2.markdown(f"**Completeness**  \n{fb.completeness}")
            f3.markdown(f"**Clarity**  \n{fb.clarity}")
            if fb.missing_points:
                st.markdown("**Missing points:**")
                for pt in fb.missing_points:
                    st.write(f"- {pt}")
            if fb.improvement_suggestions:
                st.markdown("**Improvement suggestions:**")
                for s in fb.improvement_suggestions:
                    st.write(f"- {s}")
            if fb.improved_answer:
                with st.expander("View improved interview-ready answer", icon=":material/auto_awesome:"):
                    st.markdown(fb.improved_answer)

    if st.session_state.mock_history:
        with st.expander(
            f"Practice summary ({len(st.session_state.mock_history)} answered)",
            icon=":material/history:",
        ):
            avg_score = sum(item["feedback"].practice_score for item in st.session_state.mock_history) / len(
                st.session_state.mock_history
            )
            st.caption(
                f"Average AI practice assessment across {len(st.session_state.mock_history)} "
                f"question(s): **{avg_score:.1f}/10** (for practice only)."
            )
            for idx, item in enumerate(st.session_state.mock_history, start=1):
                st.write(
                    f"{idx}. **{item['category']}** — {item['question']} "
                    f"(`{item['feedback'].practice_score}/10`)"
                )


def main() -> None:
    """Run the PrepSync AI Streamlit application."""
    init_session_state()
    _, _, top_k = render_sidebar()

    st.title(f":material/school: {APP_NAME}")
    st.caption(f"{APP_TAGLINE}  ·  {APP_DESCRIPTION}")

    if not is_valid_api_key(get_google_api_key()):
        st.info(
            "Add your Gemini API key in a local `.env` file (`GOOGLE_API_KEY=...`) to enable "
            "profile analysis, roadmap generation, questions, and RAG chat.",
            icon=":material/key:",
        )

    tabs = st.tabs(
        [
            ":material/dashboard: Dashboard",
            ":material/compare: Resume & JD Analysis",
            ":material/calendar_month: Preparation Roadmap",
            ":material/quiz: Interview Questions",
            ":material/chat: AI Study Assistant",
            ":material/record_voice_over: Mock Interview",
        ]
    )

    with tabs[0]:
        render_dashboard_tab()
    with tabs[1]:
        render_analysis_tab()
    with tabs[2]:
        render_roadmap_tab()
    with tabs[3]:
        render_questions_tab()
    with tabs[4]:
        render_study_assistant_tab(top_k=top_k)
    with tabs[5]:
        render_mock_interview_tab()


if __name__ == "__main__":
    main()
