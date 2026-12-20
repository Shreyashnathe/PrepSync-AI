"""PrepSync AI — RAG-Based Personalized Placement Preparation Assistant.

Run locally with:
    python -m streamlit run app.py
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from config import (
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
    PROJECT_ROOT,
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

# ---------------------------------------------------------------------------
# Page Config & Navigation Pages
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES: list[tuple[str, str, str]] = [
    ("Overview", ":material/dashboard:", "Readiness snapshot & next steps"),
    ("Setup & Upload", ":material/cloud_upload:", "Role, resume, JD & study notes"),
    ("Skill Gap", ":material/analytics:", "Coverage score & recommendations"),
    ("Roadmap", ":material/calendar_month:", "Time-capped day-wise schedule"),
    ("Questions", ":material/quiz:", "Role & project interview deck"),
    ("Study Chat", ":material/chat:", "RAG assistant on your notes"),
    ("Mock Interview", ":material/record_voice_over:", "Written practice & feedback"),
]
NAV_LABELS = [label for label, _, _ in NAV_PAGES]


# ---------------------------------------------------------------------------
# Lightweight In-Session File Holder (survives page navigation!)
# ---------------------------------------------------------------------------


class _StoredFile:
    """Keeps uploaded file bytes in session state so switching pages never clears them."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


# ---------------------------------------------------------------------------
# Custom CSS Design System (clean, scoped, dark SaaS aesthetic)
# ---------------------------------------------------------------------------

_CUSTOM_CSS = """
<style>
/* Subtle ambient background glow */
.stApp {
    background:
        radial-gradient(950px 440px at 18% -6%, rgba(124, 92, 255, 0.16), transparent 60%),
        radial-gradient(760px 400px at 88% 4%, rgba(56, 189, 248, 0.10), transparent 55%),
        #070B14;
}

/* Balanced top, side, and bottom viewport spacing */
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 3.1rem !important;
}
.block-container,
div[data-testid="stMainBlockContainer"] {
    padding-top: 3.6rem !important;
    padding-right: clamp(1.5rem, 4vw, 3.5rem) !important;
    padding-left: clamp(1.5rem, 4vw, 3.5rem) !important;
    padding-bottom: 4rem !important;
    max-width: 1260px !important;
    margin-left: auto !important;
    margin-right: auto !important;
}
@media (max-width: 768px) {
    .block-container,
    div[data-testid="stMainBlockContainer"] {
        padding-top: 3.2rem !important;
        padding-right: 1rem !important;
        padding-left: 1rem !important;
        padding-bottom: 3rem !important;
    }
}

/* Align floating chat input bar with the main content side margins */
div[data-testid="stBottom"] {
    background: linear-gradient(to top, rgba(7, 11, 20, 0.96) 65%, transparent) !important;
}
div[data-testid="stBottom"] > div {
    padding: 0.75rem clamp(1.5rem, 4vw, 3.5rem) 1.35rem clamp(1.5rem, 4vw, 3.5rem) !important;
    max-width: 1260px !important;
    margin-left: auto !important;
    margin-right: auto !important;
}
footer { visibility: hidden; }

/* Clean sidebar spacing & collapse-safe width */
section[data-testid="stSidebar"] {
    background: #050912 !important;
    border-right: 1px solid rgba(148, 163, 184, 0.12) !important;
}
section[data-testid="stSidebar"][aria-expanded="true"] {
    min-width: 268px !important;
    max-width: 286px !important;
}
section[data-testid="stSidebar"] div[data-testid="stSidebarHeader"] {
    padding: 0.85rem 1rem 0.15rem 1rem !important;
    min-height: auto !important;
}
section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
    padding: 0.25rem 1.05rem 1.75rem 1.05rem !important;
    overflow-x: hidden !important;
}
.ps-nav-label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #64748B;
    margin: 0.4rem 0 0.45rem 0.25rem;
}
/* Sleek left-aligned button navigation in sidebar */
section[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.56rem 0.85rem !important;
    border-radius: 10px !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    color: #CBD5E1 !important;
    box-shadow: none !important;
    transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(148, 163, 184, 0.09) !important;
    color: #F8FAFC !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, rgba(124, 92, 255, 0.26) 0%, rgba(99, 102, 241, 0.12) 100%) !important;
    border: 1px solid rgba(124, 92, 255, 0.42) !important;
    border-left: 3px solid #8B5CF6 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    background: rgba(15, 23, 42, 0.55) !important;
    color: #CBD5E1 !important;
    justify-content: center !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    border-color: rgba(248, 113, 113, 0.45) !important;
    background: rgba(248, 113, 113, 0.10) !important;
    color: #FECACA !important;
}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
    gap: 0.35rem !important;
}

/* Consistent spacing between columns & vertical sections */
div[data-testid="stHorizontalBlock"] {
    gap: 1.15rem !important;
}
div[data-testid="stAlert"] {
    border-radius: 12px !important;
}
div[data-testid="stExpander"] {
    border-radius: 12px !important;
    border-color: rgba(148, 163, 184, 0.16) !important;
}

/* Brand mark in sidebar */
.ps-brand {
    display: flex;
    align-items: center;
    gap: 0.72rem;
    padding: 0.15rem 0.15rem 0.95rem 0.15rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.10);
    margin-bottom: 0.55rem;
}
.ps-logo {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 60%, #38BDF8 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 1rem;
    color: #FFFFFF;
    box-shadow: 0 6px 20px rgba(124, 92, 255, 0.35);
    flex-shrink: 0;
}
.ps-brand-name {
    font-size: 1.12rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    line-height: 1.15;
}
.ps-brand-tag {
    font-size: 0.73rem;
    color: #94A3B8;
    line-height: 1.2;
}

/* Sidebar workspace status card */
.ps-status-card {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 12px;
    padding: 0.95rem 1rem;
    margin: 0.95rem 0 0.9rem 0;
}
.ps-status-title {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748B;
    margin-bottom: 0.55rem;
}
.ps-status-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.8rem;
    color: #CBD5E1;
    padding: 0.26rem 0;
}
.ps-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 999px;
    margin-right: 0.4rem;
}
.ps-dot-green { background: #34D399; box-shadow: 0 0 8px rgba(52, 211, 153, 0.7); }
.ps-dot-blue { background: #60A5FA; box-shadow: 0 0 8px rgba(96, 165, 250, 0.7); }
.ps-dot-amber { background: #FBBF24; box-shadow: 0 0 8px rgba(251, 191, 36, 0.6); }
.ps-dot-muted { background: #475569; }

/* Hero banner */
.ps-hero {
    background: linear-gradient(125deg, rgba(99, 102, 241, 0.22) 0%, rgba(15, 23, 42, 0.92) 55%, rgba(56, 189, 248, 0.13) 100%);
    border: 1px solid rgba(124, 92, 255, 0.28);
    border-radius: 16px;
    padding: 1.65rem 1.95rem;
    margin: 0.2rem 0 1.45rem 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.4rem;
    flex-wrap: wrap;
}
.ps-hero-kicker {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #A78BFA;
    margin-bottom: 0.38rem;
}
.ps-hero-title {
    font-size: 1.68rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #F8FAFC;
    margin: 0 0 0.35rem 0;
    line-height: 1.22;
}
.ps-hero-sub {
    font-size: 0.93rem;
    color: #CBD5E1;
    margin: 0;
    max-width: 680px;
    line-height: 1.5;
}
.ps-chip-group {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.ps-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.34rem 0.78rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(15, 23, 42, 0.85);
    color: #E2E8F0;
}
.ps-chip-accent {
    border-color: rgba(124, 92, 255, 0.45);
    background: rgba(124, 92, 255, 0.16);
    color: #DDD6FE;
}
.ps-chip-green {
    border-color: rgba(52, 211, 153, 0.42);
    background: rgba(52, 211, 153, 0.14);
    color: #A7F3D0;
}
.ps-chip-amber {
    border-color: rgba(251, 191, 36, 0.42);
    background: rgba(251, 191, 36, 0.14);
    color: #FDE68A;
}
.ps-chip-red {
    border-color: rgba(248, 113, 113, 0.42);
    background: rgba(248, 113, 113, 0.14);
    color: #FECACA;
}

/* Custom KPI card */
.ps-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1.05rem;
    margin: 0.25rem 0 1.4rem 0;
}
@media (max-width: 900px) {
    .ps-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.ps-kpi {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    transition: border-color 0.18s ease, transform 0.18s ease;
}
.ps-kpi:hover {
    border-color: rgba(124, 92, 255, 0.42);
    transform: translateY(-1px);
}
.ps-kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #94A3B8;
    margin-bottom: 0.4rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.ps-kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.ps-kpi-foot {
    font-size: 0.77rem;
    color: #64748B;
    margin-top: 0.34rem;
}

/* Step card for onboarding */
.ps-step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 25px;
    height: 25px;
    border-radius: 7px;
    background: rgba(124, 92, 255, 0.2);
    border: 1px solid rgba(124, 92, 255, 0.4);
    color: #C4B5FD;
    font-size: 0.76rem;
    font-weight: 700;
    margin-right: 0.5rem;
}
.ps-step-head {
    display: flex;
    align-items: center;
    font-size: 0.97rem;
    font-weight: 700;
    color: #F1F5F9;
    margin-bottom: 0.45rem;
}

/* Pill cloud for skills */
.ps-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.48rem;
    margin: 0.4rem 0 0.75rem 0;
}
.ps-pill {
    display: inline-block;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    font-size: 0.79rem;
    font-weight: 500;
    border: 1px solid transparent;
}
.ps-pill-green { background: rgba(52, 211, 153, 0.13); border-color: rgba(52, 211, 153, 0.35); color: #A7F3D0; }
.ps-pill-red { background: rgba(248, 113, 113, 0.13); border-color: rgba(248, 113, 113, 0.35); color: #FECACA; }
.ps-pill-amber { background: rgba(251, 191, 36, 0.13); border-color: rgba(251, 191, 36, 0.35); color: #FDE68A; }
.ps-pill-blue { background: rgba(96, 165, 250, 0.13); border-color: rgba(96, 165, 250, 0.35); color: #BFDBFE; }
.ps-pill-violet { background: rgba(167, 139, 250, 0.14); border-color: rgba(167, 139, 250, 0.35); color: #DDD6FE; }
.ps-pill-slate { background: rgba(148, 163, 184, 0.11); border-color: rgba(148, 163, 184, 0.25); color: #CBD5E1; }

/* Section header */
.ps-section-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #F1F5F9;
    margin: 0 0 0.55rem 0;
}

/* Subtle polish & breathing room inside native bordered cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(15, 23, 42, 0.74) !important;
    border: 1px solid rgba(148, 163, 184, 0.14) !important;
    border-radius: 14px !important;
    padding: 1.15rem 1.3rem !important;
    margin-bottom: 0.35rem !important;
}
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 16px rgba(124, 92, 255, 0.28) !important;
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
    filter: brightness(1.08);
}

/* Timeline accent bar for roadmap cards */
.ps-priority-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding-left: 0.75rem;
    border-left: 3px solid #7C5CFF;
    margin-bottom: 0.55rem;
}
.ps-priority-High { border-left-color: #F87171; }
.ps-priority-Medium { border-left-color: #FBBF24; }
.ps-priority-Low { border-left-color: #60A5FA; }
.ps-topic-name {
    font-size: 1rem;
    font-weight: 700;
    color: #F8FAFC;
}

/* Checklist row */
.ps-check-row {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.86rem;
    padding: 0.34rem 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    color: #CBD5E1;
}
.ps-check-row:last-child { border-bottom: none; }
.ps-check-done { color: #A7F3D0; font-weight: 500; }

/* Divider accent */
.ps-divider {
    height: 1px;
    background: rgba(148, 163, 184, 0.12);
    margin: 0.8rem 0;
}
</style>
"""


def _inject_design_system() -> None:
    st.html(_CUSTOM_CSS)


def _esc(text: Any) -> str:
    return html.escape(str(text or ""))


def _render_hero(kicker: str, title: str, subtitle: str, chips: list[tuple[str, str]] | None = None) -> None:
    chip_html = ""
    if chips:
        items = "".join(f'<span class="ps-chip {cls}">{_esc(label)}</span>' for label, cls in chips)
        chip_html = f'<div class="ps-chip-group">{items}</div>'
    st.html(
        f"""
        <div class="ps-hero">
            <div>
                <div class="ps-hero-kicker">{_esc(kicker)}</div>
                <div class="ps-hero-title">{_esc(title)}</div>
                <p class="ps-hero-sub">{_esc(subtitle)}</p>
            </div>
            {chip_html}
        </div>
        """
    )


def _render_kpi_grid(cards: list[tuple[str, str, str]]) -> None:
    """Render a sleek responsive 4-card KPI grid."""
    html_cards = []
    for label, value, foot in cards:
        html_cards.append(
            f"""
            <div class="ps-kpi">
                <div class="ps-kpi-label">{_esc(label)}</div>
                <div class="ps-kpi-value">{_esc(value)}</div>
                <div class="ps-kpi-foot">{_esc(foot)}</div>
            </div>
            """
        )
    st.html(f'<div class="ps-kpi-grid">{"".join(html_cards)}</div>')


def _render_pill_cloud(items: list[str], variant: str = "blue", empty_text: str = "None") -> None:
    if not items:
        st.caption(empty_text)
        return
    pills = "".join(f'<span class="ps-pill ps-pill-{variant}">{_esc(item)}</span>' for item in items)
    st.html(f'<div class="ps-pills">{pills}</div>')


# ---------------------------------------------------------------------------
# Caching, Session State & Navigation Helpers
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading local embedding model (first run may take a moment)...")
def get_cached_embeddings(model_name: str = EMBEDDING_MODEL_NAME) -> Any:
    return load_embedding_model(model_name=model_name)


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "active_page": "Overview",
        "pending_page": None,
        "company_name": "",
        "job_role": "",
        "prep_days": DEFAULT_PREP_DAYS,
        "hours_per_day": DEFAULT_HOURS_PER_DAY,
        "resume_file_obj": None,
        "jd_file_obj": None,
        "jd_pasted_text": "",
        "jd_input_mode": "Paste",
        "study_file_objs": [],
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "top_k": DEFAULT_TOP_K,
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
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def go_to_page(page_label: str) -> None:
    """Safely schedule navigation before the sidebar radio widget instantiates."""
    if page_label in NAV_LABELS:
        st.session_state.pending_page = page_label
        st.rerun()


def invalidate_dependent_outputs() -> None:
    st.session_state.roadmap = None
    st.session_state.roadmap_signature = None
    st.session_state.interview_questions = []
    st.session_state.questions_meta = None
    st.session_state.mock_history = []
    st.session_state.mock_current_q = None
    st.session_state.mock_last_feedback = None


def reset_application() -> None:
    next_counter = st.session_state.get("upload_reset_counter", 0) + 1
    for key in list(st.session_state.keys()):
        if key != "upload_reset_counter":
            del st.session_state[key]
    st.session_state.upload_reset_counter = next_counter
    init_session_state()


def load_sample_demo_data() -> bool:
    """Load fictional sample resume, JD, and study notes in one click for quick testing."""
    sample_dir = PROJECT_ROOT / "sample_data"
    resume_path = sample_dir / "sample_resume.txt"
    jd_path = sample_dir / "sample_job_description.txt"
    notes_path = sample_dir / "sample_study_notes.md"

    if not (resume_path.exists() and jd_path.exists() and notes_path.exists()):
        st.error("Sample data files were not found under `sample_data/`.")
        return False

    st.session_state.company_name = "NimbusTech Systems"
    st.session_state.job_role = "Junior Backend Software Engineer"
    st.session_state.prep_days = 5
    st.session_state.hours_per_day = 3.0
    st.session_state.resume_file_obj = _StoredFile(resume_path.name, resume_path.read_bytes())
    st.session_state.jd_file_obj = None
    st.session_state.jd_input_mode = "Paste"
    st.session_state.jd_pasted_text = jd_path.read_text(encoding="utf-8")
    st.session_state.study_file_objs = [_StoredFile(notes_path.name, notes_path.read_bytes())]
    st.session_state.upload_reset_counter += 1
    return True


def _parse_csv_skills(text: str) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in (text or "").split(","):
        val = item.strip()
        if val and val.lower() not in seen:
            cleaned.append(val)
            seen.add(val.lower())
    return cleaned


def _require_api_key() -> str | None:
    key = get_google_api_key()
    if not is_valid_api_key(key):
        st.warning(
            "Google Gemini API key is missing. Copy `.env.example` to `.env`, set "
            "`GOOGLE_API_KEY`, and restart the app.",
            icon=":material/key:",
        )
        return None
    return key


# ---------------------------------------------------------------------------
# Charts & Tables
# ---------------------------------------------------------------------------


def _build_skill_breakdown_chart(gap: Any) -> alt.Chart:
    data = pd.DataFrame(
        [
            {"Group": "Matched required", "Count": len(gap.matched_required_skills), "Status": "Matched"},
            {"Group": "Missing required", "Count": len(gap.missing_required_skills), "Status": "Gap"},
            {"Group": "Matched preferred", "Count": len(gap.matched_preferred_skills), "Status": "Matched"},
            {"Group": "Missing preferred", "Count": len(gap.missing_preferred_skills), "Status": "Preferred"},
        ]
    )
    color_scale = alt.Scale(
        domain=["Matched", "Gap", "Preferred"],
        range=["#34D399", "#F87171", "#FBBF24"],
    )
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=7, size=24)
        .encode(
            x=alt.X(
                "Count:Q",
                title="Skills",
                axis=alt.Axis(tickMinStep=1, gridColor="rgba(148,163,184,0.12)", labelColor="#94A3B8", titleColor="#94A3B8"),
            ),
            y=alt.Y(
                "Group:N",
                sort=None,
                title=None,
                axis=alt.Axis(labelColor="#CBD5E1", domainColor="transparent", ticks=False),
            ),
            color=alt.Color("Status:N", scale=color_scale, legend=None),
            tooltip=["Group:N", "Count:Q"],
        )
        .properties(height=195, background="transparent")
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )


def _build_daily_hours_chart(roadmap: Any) -> alt.Chart:
    day_totals: dict[int, float] = {d: 0.0 for d in range(1, roadmap.available_days + 1)}
    for s in roadmap.sessions:
        day_totals[s.day] = round(day_totals.get(s.day, 0.0) + s.duration_hours, 2)

    df = pd.DataFrame(
        [{"Day": f"Day {d}", "Hours": hrs, "Limit": roadmap.hours_per_day} for d, hrs in day_totals.items()]
    )
    bars = (
        alt.Chart(df)
        .mark_bar(color="#7C5CFF", cornerRadiusTopLeft=7, cornerRadiusTopRight=7)
        .encode(
            x=alt.X(
                "Day:N",
                sort=list(df["Day"]),
                title=None,
                axis=alt.Axis(labelAngle=0, labelColor="#CBD5E1", domainColor="rgba(148,163,184,0.2)"),
            ),
            y=alt.Y(
                "Hours:Q",
                title="Scheduled hours",
                scale=alt.Scale(domain=[0, max(roadmap.hours_per_day * 1.18, df["Hours"].max() * 1.18, 1)]),
                axis=alt.Axis(gridColor="rgba(148,163,184,0.12)", labelColor="#94A3B8", titleColor="#94A3B8"),
            ),
            tooltip=[
                "Day:N",
                alt.Tooltip("Hours:Q", format=".1f"),
                alt.Tooltip("Limit:Q", title="Daily limit", format=".1f"),
            ],
        )
    )
    limit_rule = (
        alt.Chart(pd.DataFrame({"Limit": [roadmap.hours_per_day]}))
        .mark_rule(color="#FBBF24", strokeDash=[5, 4], size=2)
        .encode(y="Limit:Q")
    )
    return (
        (bars + limit_rule)
        .properties(height=215, background="transparent")
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )


def _build_skill_matrix_df(gap: Any) -> pd.DataFrame:
    partial_set = {s.lower() for s in gap.partially_matched_skills}
    rows: list[dict[str, str]] = []
    for s in gap.matched_required_skills:
        rows.append({"Skill": s, "Requirement": "Required", "Status": "Matched"})
    for s in gap.missing_required_skills:
        status = "Partial match" if s.lower() in partial_set else "Not evidenced"
        rows.append({"Skill": s, "Requirement": "Required", "Status": status})
    for s in gap.matched_preferred_skills:
        rows.append({"Skill": s, "Requirement": "Preferred", "Status": "Matched"})
    for s in gap.missing_preferred_skills:
        rows.append({"Skill": s, "Requirement": "Preferred", "Status": "Not evidenced"})
    for s in gap.additional_relevant_skills[:20]:
        rows.append({"Skill": s, "Requirement": "Resume bonus", "Status": "Evidenced"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Action Pipelines
# ---------------------------------------------------------------------------


def run_profile_analysis() -> None:
    api_key = _require_api_key()
    if not api_key:
        return

    resume_file = st.session_state.resume_file_obj
    jd_file = st.session_state.jd_file_obj
    jd_pasted = st.session_state.jd_pasted_text
    company_name = st.session_state.company_name
    job_role = st.session_state.job_role

    if resume_file is None:
        st.warning("Upload a student resume (PDF or TXT) in Step 2 first.", icon=":material/upload_file:")
        return
    if jd_file is None and not (jd_pasted or "").strip():
        st.warning("Upload a job description file or paste the JD text in Step 2.", icon=":material/description:")
        return

    sig = compute_files_signature(
        [resume_file, jd_file],
        company_name.strip(),
        job_role.strip(),
        (jd_pasted or "").strip(),
    )
    if st.session_state.profile_signature == sig and st.session_state.resume_analysis is not None:
        st.info("Profile analysis is already up to date for these inputs.", icon=":material/info:")
        return

    with st.status("Analyzing resume and job description...", expanded=True) as status:
        try:
            st.write("1. Extracting text (redacting resume emails, phones & profile links)...")
            resume_text = extract_resume_text(resume_file, redact_pii=True)
            jd_text = extract_jd_text(uploaded_file=jd_file, pasted_text=jd_pasted)

            st.write("2. Running parallel structured extraction (`RunnableParallel` + Gemini)...")
            llm = get_llm(api_key=api_key, model_name=get_gemini_model())
            resume_analysis, jd_analysis = analyze_resume_and_jd(
                resume_text=resume_text,
                jd_text=jd_text,
                llm=llm,
                company_name=company_name,
                job_role=job_role,
            )

            st.write("3. Computing deterministic skill coverage and recommendations...")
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

            status.update(label="Profile & skill gap analysis complete!", state="complete")
            st.toast("Profile analyzed! Open Skill Gap or Roadmap.", icon=":material/check_circle:")
        except Exception as exc:
            status.update(label="Analysis failed", state="error")
            st.error(get_friendly_error_message(exc), icon=":material/error:")


def process_study_materials() -> None:
    study_files = st.session_state.study_file_objs
    chunk_size = int(st.session_state.chunk_size)
    chunk_overlap = int(st.session_state.chunk_overlap)

    if not study_files:
        st.warning("Upload at least one PDF, TXT, or Markdown study document in Step 3.", icon=":material/menu_book:")
        return
    if chunk_overlap >= chunk_size:
        st.error("Chunk overlap must be smaller than chunk size.")
        return

    sig = compute_files_signature(study_files, chunk_size, chunk_overlap)
    if st.session_state.vector_store is not None and st.session_state.study_signature == sig:
        st.info("These exact study materials are already indexed.", icon=":material/info:")
        return

    with st.status("Indexing study materials into FAISS...", expanded=True) as status:
        st.write("1. Loading study documents...")
        load_result = ingest_study_materials(study_files)
        for err in load_result.errors:
            st.warning(err, icon=":material/warning:")

        if not load_result.documents:
            status.update(label="No readable study materials found", state="error")
            st.error("Could not extract readable text from uploaded study files.")
            return

        st.write(f"2. Splitting text into chunks (size={chunk_size}, overlap={chunk_overlap})...")
        try:
            chunks = split_documents(load_result.documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            if not chunks:
                raise ValueError("Uploaded study files produced no non-empty chunks.")
        except Exception as exc:
            status.update(label="Text splitting failed", state="error")
            st.error(get_friendly_error_message(exc))
            return

        st.write(f"3. Generating local embeddings with `{EMBEDDING_MODEL_NAME}`...")
        try:
            embeddings = get_cached_embeddings(EMBEDDING_MODEL_NAME)
        except Exception as exc:
            status.update(label="Embedding model failed to load", state="error")
            st.error(get_friendly_error_message(exc))
            return

        st.write("4. Building in-memory FAISS vector index...")
        try:
            vector_store = create_vector_store(chunks, embeddings)
        except Exception as exc:
            status.update(label="FAISS indexing failed", state="error")
            st.error(get_friendly_error_message(exc))
            return

        st.session_state.vector_store = vector_store
        st.session_state.study_chunks = chunks
        st.session_state.study_sources = load_result.loaded_sources
        st.session_state.study_pages = load_result.total_pages
        st.session_state.study_signature = sig
        st.session_state.chat_messages = []
        st.session_state.pending_study_prompt = None

        status.update(label=f"Indexed {len(load_result.loaded_sources)} file(s), {len(chunks)} chunks", state="complete")
        st.toast("Study notes indexed in FAISS!", icon=":material/check_circle:")


# ---------------------------------------------------------------------------
# Minimal, Clean Sidebar (Navigation + Status Only)
# ---------------------------------------------------------------------------


def render_sidebar() -> str:
    # Apply programmatic navigation before rendering nav buttons.
    if st.session_state.pending_page:
        st.session_state.active_page = st.session_state.pending_page
        st.session_state.pending_page = None

    current_page = st.session_state.active_page
    if current_page not in NAV_LABELS:
        current_page = "Overview"
        st.session_state.active_page = current_page

    with st.sidebar:
        st.html(
            f"""
            <div class="ps-brand">
                <div class="ps-logo">PS</div>
                <div>
                    <div class="ps-brand-name">{_esc(APP_NAME)}</div>
                    <div class="ps-brand-tag">Placement Prep Studio</div>
                </div>
            </div>
            <div class="ps-nav-label">Menu</div>
            """
        )

        for label, icon, _desc in NAV_PAGES:
            is_active = label == current_page
            if st.button(
                label,
                icon=icon,
                type="primary" if is_active else "tertiary",
                width="stretch",
                key=f"nav_btn_{label}",
            ):
                if not is_active:
                    st.session_state.active_page = label
                    st.rerun()

        jd = st.session_state.jd_analysis
        gap = st.session_state.skill_gap
        api_ready = is_valid_api_key(get_google_api_key())
        profile_ready = st.session_state.resume_analysis is not None
        kb_ready = st.session_state.vector_store is not None
        company = (jd.company_name if jd and jd.company_name else "") or st.session_state.company_name or "Not set"
        role = (jd.job_title if jd and jd.job_title else "") or st.session_state.job_role or "Not set"
        total_hrs = st.session_state.prep_days * st.session_state.hours_per_day

        cov_text = (
            f"{gap.required_skill_coverage:.1f}%"
            if (gap is not None and gap.required_skill_coverage is not None)
            else "—"
        )

        st.html(
            f"""
            <div class="ps-status-card">
                <div class="ps-status-title">Workspace</div>
                <div class="ps-status-row" title="{_esc(company)}">
                    <span>Company</span>
                    <strong style="color:#E2E8F0; max-width:132px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{_esc(company)}</strong>
                </div>
                <div class="ps-status-row" title="{_esc(role)}">
                    <span>Role</span>
                    <strong style="color:#E2E8F0; max-width:132px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{_esc(role)}</strong>
                </div>
                <div class="ps-status-row">
                    <span>Budget</span>
                    <strong style="color:#C4B5FD;">{total_hrs:.1f} hrs</strong>
                </div>
                <div class="ps-status-row">
                    <span>Coverage</span>
                    <strong style="color:#A7F3D0;">{_esc(cov_text)}</strong>
                </div>
                <div class="ps-divider"></div>
                <div class="ps-status-row">
                    <span><span class="ps-dot {'ps-dot-green' if api_ready else 'ps-dot-amber'}"></span>Gemini API</span>
                    <span>{'Ready' if api_ready else 'Missing'}</span>
                </div>
                <div class="ps-status-row">
                    <span><span class="ps-dot {'ps-dot-green' if profile_ready else 'ps-dot-muted'}"></span>Profile</span>
                    <span>{'Analyzed' if profile_ready else 'Pending'}</span>
                </div>
                <div class="ps-status-row">
                    <span><span class="ps-dot {'ps-dot-blue' if kb_ready else 'ps-dot-muted'}"></span>Study KB</span>
                    <span>{f'{len(st.session_state.study_chunks)} chunks' if kb_ready else 'Empty'}</span>
                </div>
            </div>
            """
        )

        if st.button("Reset workspace", icon=":material/restart_alt:", type="secondary", width="stretch"):
            reset_application()
            st.rerun()

        with st.expander("Privacy & model info", icon=":material/shield:"):
            st.caption(f"**Model:** `{get_gemini_model()}`")
            st.caption(PRIVACY_NOTICE)

    return st.session_state.active_page


# ---------------------------------------------------------------------------
# Page 1: Overview Dashboard
# ---------------------------------------------------------------------------


def render_overview_page() -> None:
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap
    roadmap = st.session_state.roadmap
    company = (jd.company_name if jd and jd.company_name else "") or st.session_state.company_name
    role = (jd.job_title if jd and jd.job_title else "") or st.session_state.job_role
    total_hrs = st.session_state.prep_days * st.session_state.hours_per_day

    chips: list[tuple[str, str]] = []
    if company:
        chips.append((company, "ps-chip-accent"))
    if role:
        chips.append((role, "ps-chip"))
    if gap is not None and gap.required_skill_coverage is not None:
        cov = gap.required_skill_coverage
        cls = "ps-chip-green" if cov >= 70 else ("ps-chip-amber" if cov >= 40 else "ps-chip-red")
        chips.append((f"{cov:.1f}% skill coverage", cls))

    _render_hero(
        kicker="PrepSync AI · Placement Preparation Studio",
        title="Personalized prep for every company and role.",
        subtitle=(
            "Analyze your resume against a real job description, spot unverified skill gaps, "
            "build a time-bound study plan, and chat with your own notes using RAG."
        ),
        chips=chips or [("Session-private", "ps-chip-accent"), ("Local FAISS RAG", "ps-chip")],
    )

    if gap is not None:
        cov_val = f"{gap.required_skill_coverage:.1f}%" if gap.required_skill_coverage is not None else "N/A"
        cov_foot = (
            f"{len(gap.matched_required_skills)} of {gap.total_required_skills} required matched"
            if gap.total_required_skills
            else "No mandatory skills listed"
        )
        matched_val = str(len(gap.matched_required_skills))
        missing_val = str(len(gap.missing_required_skills))
    else:
        cov_val, cov_foot = "—", "Run analysis to compute"
        matched_val, missing_val = "—", "Pending profile analysis"

    _render_kpi_grid(
        [
            ("Required Skill Coverage", cov_val, cov_foot),
            ("Matched Required", matched_val, "Evidenced in resume"),
            ("Missing / Unverified", missing_val, "Not yet evidenced"),
            (
                "Prep Budget",
                f"{total_hrs:.1f} hrs",
                f"{st.session_state.prep_days}d × {st.session_state.hours_per_day:.1f}h · {len(st.session_state.study_sources)} note(s)",
            ),
        ]
    )

    if gap is None:
        with st.container(border=True):
            st.markdown('<div class="ps-section-title">Quick start — get up and running in under a minute</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                with st.container(border=True, height="stretch"):
                    st.html('<div class="ps-step-head"><span class="ps-step-num">1</span>Target & Documents</div>')
                    st.caption("Enter company & role, upload your resume, and paste/upload the job description.")
            with c2:
                with st.container(border=True, height="stretch"):
                    st.html('<div class="ps-step-head"><span class="ps-step-num">2</span>Parallel AI Analysis</div>')
                    st.caption("LangChain extracts structured skills in parallel and computes exact coverage in Python.")
            with c3:
                with st.container(border=True, height="stretch"):
                    st.html('<div class="ps-step-head"><span class="ps-step-num">3</span>Plan, Practice & RAG</div>')
                    st.caption("Generate a realistic roadmap, interview Q&As, and ask questions over your study notes.")

            st.space("small")
            a1, a2, _ = st.columns([1.1, 1.1, 2])
            if a1.button("Go to Setup & Upload", type="primary", icon=":material/cloud_upload:", width="stretch"):
                go_to_page("Setup & Upload")
            if a2.button("Load sample demo", icon=":material/science:", width="stretch"):
                if load_sample_demo_data():
                    go_to_page("Setup & Upload")
        return

    # Next action callout with one-click navigation
    if roadmap is None:
        next_msg, target_page, btn_text = (
            "Your skill gap is ready. Generate a realistic day-wise study plan.",
            "Roadmap",
            "Open Roadmap",
        )
    elif not st.session_state.interview_questions:
        next_msg, target_page, btn_text = (
            "Roadmap is set. Practice tailored technical & project interview questions.",
            "Questions",
            "Open Questions",
        )
    elif st.session_state.vector_store is None:
        next_msg, target_page, btn_text = (
            "Upload & index your study notes to unlock citation-backed RAG answers.",
            "Setup & Upload",
            "Add Study Notes",
        )
    else:
        next_msg, target_page, btn_text = (
            "Everything is loaded! Revise with your RAG assistant or run a mock round.",
            "Study Chat",
            "Open Study Chat",
        )

    with st.container(border=True):
        nc1, nc2 = st.columns([3, 1], vertical_alignment="center")
        nc1.markdown(f":blue[:material/arrow_forward:] **Recommended next step:** {next_msg}")
        if nc2.button(btn_text, type="primary", width="stretch"):
            go_to_page(target_page)

    left, right = st.columns([1.35, 1])
    with left:
        with st.container(border=True, height="stretch"):
            st.markdown('<div class="ps-section-title">Skill match snapshot</div>', unsafe_allow_html=True)
            st.altair_chart(_build_skill_breakdown_chart(gap))
            st.caption("Documented skill coverage compares resume evidence against mandatory JD skills — not an ATS score.")
    with right:
        with st.container(border=True, height="stretch"):
            st.markdown('<div class="ps-section-title">Preparation checklist</div>', unsafe_allow_html=True)
            steps = [
                ("Resume & JD analyzed", st.session_state.resume_analysis is not None),
                ("Skill gap reviewed", st.session_state.skill_gap is not None),
                ("Day-wise roadmap generated", roadmap is not None),
                ("Interview questions ready", bool(st.session_state.interview_questions)),
                ("Study notes indexed in FAISS", st.session_state.vector_store is not None),
                ("Mock interview practiced", bool(st.session_state.mock_history)),
            ]
            done = sum(1 for _, ok in steps if ok)
            st.progress(done / len(steps), text=f"{done} / {len(steps)} steps completed")
            rows_html = []
            for label, ok in steps:
                icon = "✓" if ok else "○"
                cls = "ps-check-done" if ok else ""
                rows_html.append(f'<div class="ps-check-row {cls}"><span>{icon}</span><span>{_esc(label)}</span></div>')
            st.html("".join(rows_html))

    if roadmap is not None:
        with st.container(border=True):
            st.markdown('<div class="ps-section-title">Daily study load vs. limit</div>', unsafe_allow_html=True)
            st.altair_chart(_build_daily_hours_chart(roadmap))


# ---------------------------------------------------------------------------
# Page 2: Spacious Setup & Upload Workspace
# ---------------------------------------------------------------------------


def render_setup_page() -> None:
    _render_hero(
        kicker="Step-by-step setup",
        title="Upload your target role & study materials",
        subtitle="Files stay isolated inside your session. Detected contact details are redacted before sending resume text to Gemini.",
        chips=[("PII-redacted", "ps-chip-green"), ("No permanent storage", "ps-chip")],
    )

    if not is_valid_api_key(get_google_api_key()):
        st.info(
            "Add your Gemini API key in a local `.env` file (`GOOGLE_API_KEY=...`) to enable "
            "AI analysis, roadmaps, questions, and chat. You can still load & index study notes locally.",
            icon=":material/key:",
        )

    suffix = st.session_state.upload_reset_counter

    # Quick demo bar
    with st.container(border=True):
        dc1, dc2 = st.columns([3, 1.1], vertical_alignment="center")
        dc1.markdown(
            "**:material/science: Want to try PrepSync AI right away?**  \n"
            "<span style='color:#94A3B8;font-size:0.86rem;'>Load a fictional Computer Engineering resume, backend JD, and study notes in one click.</span>",
            unsafe_allow_html=True,
        )
        if dc2.button("Load sample data", icon=":material/bolt:", width="stretch"):
            if load_sample_demo_data():
                st.toast("Sample data loaded! Click 'Analyze profile' & 'Index study notes'.", icon=":material/check_circle:")
                st.rerun()

    # Step 1 & Step 2 spacious grid
    col_role, col_docs = st.columns([1, 1.45])

    with col_role:
        with st.container(border=True, height="stretch"):
            st.html('<div class="ps-step-head"><span class="ps-step-num">1</span>Target Role & Schedule</div>')
            st.caption("Leave company/role blank to auto-extract from the job description.")
            st.session_state.company_name = st.text_input(
                "Company name",
                value=st.session_state.company_name,
                placeholder="e.g., Infosys, NimbusTech, Atlassian",
            )
            st.session_state.job_role = st.text_input(
                "Job role",
                value=st.session_state.job_role,
                placeholder="e.g., Software Engineer / Backend Intern",
            )
            d1, d2 = st.columns(2)
            st.session_state.prep_days = int(
                d1.number_input(
                    "Preparation days",
                    min_value=MIN_PREP_DAYS,
                    max_value=MAX_PREP_DAYS,
                    value=int(st.session_state.prep_days),
                    step=1,
                )
            )
            st.session_state.hours_per_day = float(
                d2.number_input(
                    "Study hours / day",
                    min_value=MIN_HOURS_PER_DAY,
                    max_value=MAX_HOURS_PER_DAY,
                    value=float(st.session_state.hours_per_day),
                    step=0.5,
                )
            )
            budget = st.session_state.prep_days * st.session_state.hours_per_day
            st.html(f'<div style="margin-top:0.4rem;"><span class="ps-chip ps-chip-accent">Total study budget: {budget:.1f} hrs</span></div>')

    with col_docs:
        with st.container(border=True, height="stretch"):
            st.html('<div class="ps-step-head"><span class="ps-step-num">2</span>Resume & Job Description</div>')
            uploaded_resume = st.file_uploader(
                "Student resume (PDF or TXT)",
                type=["pdf", "txt"],
                accept_multiple_files=False,
                key=f"setup_resume_{suffix}",
            )
            if uploaded_resume is not None:
                st.session_state.resume_file_obj = _StoredFile(uploaded_resume.name, uploaded_resume.getvalue())
            if st.session_state.resume_file_obj is not None:
                st.caption(f":green[:material/check_circle:] Ready: `{st.session_state.resume_file_obj.name}`")

            jd_mode = st.segmented_control(
                "Job description input",
                options=["Paste", "Upload"],
                default=st.session_state.jd_input_mode,
                key=f"setup_jd_mode_{suffix}",
            ) or "Paste"
            st.session_state.jd_input_mode = jd_mode

            if jd_mode == "Upload":
                uploaded_jd = st.file_uploader(
                    "Job description file (PDF, TXT, MD)",
                    type=["pdf", "txt", "md"],
                    accept_multiple_files=False,
                    key=f"setup_jd_file_{suffix}",
                )
                if uploaded_jd is not None:
                    st.session_state.jd_file_obj = _StoredFile(uploaded_jd.name, uploaded_jd.getvalue())
                if st.session_state.jd_file_obj is not None:
                    st.caption(f":green[:material/check_circle:] Ready: `{st.session_state.jd_file_obj.name}`")
            else:
                st.session_state.jd_pasted_text = st.text_area(
                    "Paste job description",
                    value=st.session_state.jd_pasted_text,
                    height=135,
                    placeholder="Paste the complete job description here...",
                    key=f"setup_jd_text_{suffix}",
                )

    if st.button("Analyze profile & compute skill gap", type="primary", icon=":material/analytics:", width="stretch"):
        run_profile_analysis()

    st.space("small")

    # Step 3: Study materials for RAG
    with st.container(border=True):
        st.html('<div class="ps-step-head"><span class="ps-step-num">3</span>Study Materials for RAG Assistant <span style="font-size:0.76rem;color:#94A3B8;font-weight:500;margin-left:0.4rem;">(Optional)</span></div>')
        st.caption("Upload class notes, DBMS/OS/DSA guides, cheatsheets, or documented past interview experiences.")
        sc1, sc2 = st.columns([1.8, 1])
        with sc1:
            uploaded_notes = st.file_uploader(
                "Study notes (PDF, TXT, MD — multiple allowed)",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                key=f"setup_notes_{suffix}",
            )
            if uploaded_notes:
                st.session_state.study_file_objs = [_StoredFile(f.name, f.getvalue()) for f in uploaded_notes]
            if st.session_state.study_file_objs:
                names = [f.name for f in st.session_state.study_file_objs]
                _render_pill_cloud(names, "blue")
        with sc2:
            with st.expander("Chunking & retrieval tuning", icon=":material/tune:", expanded=True):
                st.session_state.chunk_size = st.slider(
                    "Chunk size (chars)",
                    MIN_CHUNK_SIZE,
                    MAX_CHUNK_SIZE,
                    int(st.session_state.chunk_size),
                    step=100,
                )
                max_overlap = min(MAX_CHUNK_OVERLAP, st.session_state.chunk_size - 50)
                st.session_state.chunk_overlap = st.slider(
                    "Chunk overlap (chars)",
                    MIN_CHUNK_OVERLAP,
                    max_overlap,
                    min(int(st.session_state.chunk_overlap), max_overlap),
                    step=50,
                )
                st.session_state.top_k = st.slider(
                    "Top-k retrieved chunks",
                    MIN_TOP_K,
                    MAX_TOP_K,
                    int(st.session_state.top_k),
                )

        if st.button("Index study materials in FAISS", icon=":material/library_add:", width="stretch"):
            process_study_materials()


# ---------------------------------------------------------------------------
# Page 3: Skill Gap Analysis
# ---------------------------------------------------------------------------


def render_skill_gap_page() -> None:
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    _render_hero(
        kicker="Deterministic skill matching",
        title="Resume & job description analysis",
        subtitle="Equivalent aliases (e.g., Postgres ↔ PostgreSQL, AWS ↔ Amazon Web Services) are normalized while distinct skills like Java and JavaScript remain separate.",
    )

    if resume is None or jd is None or gap is None:
        with st.container(border=True):
            st.markdown("#### No analysis available yet")
            st.caption("Upload your resume and job description on the Setup page first.")
            if st.button("Go to Setup & Upload", type="primary", icon=":material/cloud_upload:"):
                go_to_page("Setup & Upload")
        return

    c_req, c_pref = st.columns(2)
    with c_req:
        with st.container(border=True, height="stretch"):
            st.markdown('<div class="ps-section-title">Required skill coverage</div>', unsafe_allow_html=True)
            if gap.required_skill_coverage is not None:
                st.metric(
                    "Mandatory skills evidenced",
                    f"{gap.required_skill_coverage:.1f}%",
                    f"{len(gap.matched_required_skills)} / {gap.total_required_skills} matched",
                )
                st.progress(min(1.0, gap.required_skill_coverage / 100.0))
            else:
                st.warning("Unavailable — no mandatory skills detected in JD.")
    with c_pref:
        with st.container(border=True, height="stretch"):
            st.markdown('<div class="ps-section-title">Preferred skill coverage</div>', unsafe_allow_html=True)
            if gap.preferred_skill_coverage is not None:
                st.metric(
                    "Nice-to-have skills evidenced",
                    f"{gap.preferred_skill_coverage:.1f}%",
                    f"{len(gap.matched_preferred_skills)} / {gap.total_preferred_skills} matched",
                )
                st.progress(min(1.0, gap.preferred_skill_coverage / 100.0))
            else:
                st.caption("No separate preferred skills listed in the job description.")

    st.caption(
        "Formula: `(Matched required / Total required) × 100`. Missing skills are **not evidenced in your resume** — "
        "not proof you lack them. This is NOT an ATS score or hiring probability."
    )

    s1, s2 = st.columns(2)
    with s1:
        with st.container(border=True, height="stretch"):
            st.markdown('<div class="ps-section-title">Matched required skills</div>', unsafe_allow_html=True)
            _render_pill_cloud(gap.matched_required_skills, "green", "None matched yet")
            st.space("small")
            st.markdown('<div class="ps-section-title">Matched preferred skills</div>', unsafe_allow_html=True)
            _render_pill_cloud(gap.matched_preferred_skills, "blue", "None matched yet")
            st.space("small")
            st.markdown('<div class="ps-section-title">Additional resume skills</div>', unsafe_allow_html=True)
            _render_pill_cloud(gap.additional_relevant_skills[:20], "slate", "None")
    with s2:
        with st.container(border=True, height="stretch"):
            st.markdown('<div class="ps-section-title">Missing / unverified required skills</div>', unsafe_allow_html=True)
            _render_pill_cloud(gap.missing_required_skills, "red", "All required skills matched!")
            st.space("small")
            st.markdown('<div class="ps-section-title">Partially matched (verify)</div>', unsafe_allow_html=True)
            _render_pill_cloud(gap.partially_matched_skills, "amber", "None")
            st.space("small")
            st.markdown('<div class="ps-section-title">Missing / unverified preferred skills</div>', unsafe_allow_html=True)
            _render_pill_cloud(gap.missing_preferred_skills, "violet", "None")

    matrix_df = _build_skill_matrix_df(gap)
    if not matrix_df.empty:
        with st.expander("Interactive skill comparison table", icon=":material/table_chart:"):
            status_filter = st.pills("Filter status", options=["All", "Matched", "Not evidenced", "Partial match"], default="All", label_visibility="collapsed")
            view_df = matrix_df if status_filter in (None, "All") else matrix_df[matrix_df["Status"] == status_filter]
            st.dataframe(view_df, hide_index=True)

    if gap.strengths or gap.preparation_priorities or gap.actionable_recommendations:
        r1, r2 = st.columns(2)
        with r1:
            with st.container(border=True, height="stretch"):
                st.markdown('<div class="ps-section-title">Relevant strengths</div>', unsafe_allow_html=True)
                for item in gap.strengths:
                    st.write(f"- {item}")
                if gap.recommended_topics:
                    st.space("small")
                    st.markdown('<div class="ps-section-title">Recommended topics</div>', unsafe_allow_html=True)
                    _render_pill_cloud(gap.recommended_topics, "blue")
        with r2:
            with st.container(border=True, height="stretch"):
                st.markdown('<div class="ps-section-title">Preparation priorities</div>', unsafe_allow_html=True)
                for idx, item in enumerate(gap.preparation_priorities, start=1):
                    st.write(f"{idx}. {item}")
                if gap.actionable_recommendations:
                    st.space("small")
                    st.markdown('<div class="ps-section-title">Actionable recommendations</div>', unsafe_allow_html=True)
                    for item in gap.actionable_recommendations:
                        st.write(f"- {item}")

    with st.expander("Review & edit extracted skills", icon=":material/edit:"):
        st.caption("Edit any skill list to fix extraction mistakes. Updating recomputes exact coverage in Python.")
        e1, e2, e3 = st.columns(3)
        edited_resume = e1.text_area("Resume skills", value=", ".join(resume.technical_skills), height=95)
        edited_req = e2.text_area("JD required skills", value=", ".join(jd.required_skills), height=95)
        edited_pref = e3.text_area("JD preferred skills", value=", ".join(jd.preferred_skills), height=95)
        if st.button("Update & recompute skill gap", type="primary", icon=":material/refresh:"):
            updated_resume = resume.model_copy(update={"technical_skills": _parse_csv_skills(edited_resume)})
            updated_jd = jd.model_copy(
                update={"required_skills": _parse_csv_skills(edited_req), "preferred_skills": _parse_csv_skills(edited_pref)}
            )
            st.session_state.resume_analysis = updated_resume
            st.session_state.jd_analysis = updated_jd
            st.session_state.skill_gap = analyze_skill_gap_deterministic(updated_resume, updated_jd)
            invalidate_dependent_outputs()
            st.toast("Skill lists updated and coverage recomputed!", icon=":material/check_circle:")
            st.rerun()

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
        with st.expander("Extracted JD requirements", icon=":material/work:"):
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
                _render_pill_cloud(jd.domain_knowledge, "blue")
            if jd.soft_skills:
                st.markdown("**Soft skills**")
                _render_pill_cloud(jd.soft_skills, "slate")


# ---------------------------------------------------------------------------
# Page 4: Preparation Roadmap
# ---------------------------------------------------------------------------


def render_roadmap_page() -> None:
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap
    days = int(st.session_state.prep_days)
    hours = float(st.session_state.hours_per_day)

    _render_hero(
        kicker="Sequential LCEL workflow",
        title="Personalized preparation roadmap",
        subtitle="Topics are prioritized in strict order and capped in Python so scheduled hours never exceed your available budget.",
        chips=[(f"{days} days", "ps-chip-accent"), (f"{hours:.1f} hrs/day", "ps-chip"), (f"{days * hours:.1f} hrs total", "ps-chip-green")],
    )

    if resume is None or jd is None or gap is None:
        with st.container(border=True):
            st.markdown("#### Profile analysis required")
            st.caption("Analyze your resume and job description on Setup first.")
            if st.button("Go to Setup & Upload", type="primary", icon=":material/cloud_upload:"):
                go_to_page("Setup & Upload")
        return

    with st.container(border=True):
        c_info, c_btn = st.columns([2.4, 1], vertical_alignment="center")
        c_info.markdown(
            f"**{jd.company_name or 'Target Company'} — {jd.job_title or 'Target Role'}**  \n"
            f"Budget: **{days} day(s) × {hours:.1f} hrs/day = {days * hours:.1f} total hrs** "
            "· Adjust time in Setup & regenerate anytime."
        )
        btn_label = "Regenerate roadmap" if st.session_state.roadmap else "Generate roadmap"
        if c_btn.button(btn_label, type="primary", icon=":material/calendar_month:", width="stretch"):
            api_key = _require_api_key()
            if api_key:
                with st.spinner("Prioritizing topics and building a realistic schedule..."):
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
                        st.toast("Roadmap generated!", icon=":material/check_circle:")
                    except Exception as exc:
                        st.error(get_friendly_error_message(exc))

    roadmap = st.session_state.roadmap
    if roadmap is None:
        return

    if st.session_state.roadmap_signature != compute_text_signature(days, hours):
        st.warning("Study budget changed since this roadmap was generated. Click **Regenerate roadmap** to sync.", icon=":material/schedule:")

    buffer_hrs = max(0.0, roadmap.total_available_hours - roadmap.total_scheduled_hours)
    _render_kpi_grid(
        [
            ("Available Budget", f"{roadmap.total_available_hours:.1f} hrs", f"{roadmap.available_days} day(s)"),
            ("Scheduled Hours", f"{roadmap.total_scheduled_hours:.1f} hrs", "Time-budget enforced"),
            ("Buffer Remaining", f"{buffer_hrs:.1f} hrs", "Flex / revision room"),
            ("Study Sessions", str(len(roadmap.sessions)), f"{len(roadmap.deferred_topics)} deferred"),
        ]
    )

    if roadmap.strategy_summary:
        st.info(roadmap.strategy_summary, icon=":material/lightbulb:")

    with st.container(border=True):
        st.markdown('<div class="ps-section-title">Daily study load vs. daily limit</div>', unsafe_allow_html=True)
        st.altair_chart(_build_daily_hours_chart(roadmap))

    ex1, ex2, _ = st.columns([1, 1, 2])
    ex1.download_button(
        "Download Markdown (.md)",
        data=roadmap_to_markdown(roadmap),
        file_name="prepsync_roadmap.md",
        mime="text/markdown",
        icon=":material/download:",
        width="stretch",
    )
    ex2.download_button(
        "Download CSV (.csv)",
        data=roadmap_to_csv(roadmap),
        file_name="prepsync_roadmap.csv",
        mime="text/csv",
        icon=":material/table_view:",
        width="stretch",
    )

    overview_df = pd.DataFrame(
        [
            {
                "Day": f"Day {s.day}",
                "Topic": s.topic,
                "Priority": s.priority,
                "Hours": s.duration_hours,
                "Study material": s.study_material_ref,
            }
            for s in roadmap.sessions
        ]
    )
    if not overview_df.empty:
        with st.expander("Schedule overview table", icon=":material/table_chart:"):
            st.dataframe(
                overview_df,
                hide_index=True,
                column_config={
                    "Hours": st.column_config.ProgressColumn(
                        "Duration (hrs)",
                        format="%.1f h",
                        min_value=0,
                        max_value=float(max(roadmap.hours_per_day, 1.0)),
                    )
                },
            )

    unique_days = sorted({s.day for s in roadmap.sessions})
    picked_day = (
        st.segmented_control("Filter by day", options=["All days"] + [f"Day {d}" for d in unique_days], default="All days")
        if len(unique_days) > 1
        else "All days"
    )
    filtered = [s for s in roadmap.sessions if picked_day in (None, "All days") or f"Day {s.day}" == picked_day]

    badge_cls_map = {"High": "ps-chip-red", "Medium": "ps-chip-amber", "Low": "ps-chip"}
    current_day = None
    for s in filtered:
        if s.day != current_day:
            current_day = s.day
            st.markdown(f"#### Day {s.day}")
        bcls = badge_cls_map.get(s.priority, "ps-chip")
        with st.container(border=True):
            st.html(
                f"""
                <div class="ps-priority-bar ps-priority-{_esc(s.priority)}">
                    <span class="ps-topic-name">{_esc(s.topic)}</span>
                    <div class="ps-chip-group">
                        <span class="ps-chip {bcls}">{_esc(s.priority)} priority</span>
                        <span class="ps-chip">{s.duration_hours:.1f} hrs</span>
                    </div>
                </div>
                """
            )
            st.write(f"**Objective:** {s.learning_objective}")
            if s.subtopics:
                _render_pill_cloud(s.subtopics, "blue")
            if s.practice_activity:
                st.write(f"**Practice:** {s.practice_activity}")
            st.caption(f":material/menu_book: Study material: {s.study_material_ref}")

    if roadmap.deferred_topics:
        with st.expander("Deferred topics (time budget too tight)", icon=":material/low_priority:"):
            st.caption("Deferred to keep your schedule realistic:")
            _render_pill_cloud(roadmap.deferred_topics, "amber")


# ---------------------------------------------------------------------------
# Page 5: Interview Questions Deck
# ---------------------------------------------------------------------------


def render_questions_page() -> None:
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    _render_hero(
        kicker="RunnableParallel & anti-fabrication",
        title="Tailored interview questions",
        subtitle="Questions are grounded strictly in the target JD and your actual resume projects — clearly labeled Predicted vs Documented.",
    )

    if resume is None or jd is None or gap is None:
        with st.container(border=True):
            st.markdown("#### Profile analysis required")
            st.caption("Analyze your resume and job description on Setup first.")
            if st.button("Go to Setup & Upload", type="primary", icon=":material/cloud_upload:"):
                go_to_page("Setup & Upload")
        return

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2, 1.5, 0.9, 1.1], vertical_alignment="bottom")
        category = c1.selectbox("Category", options=QUESTION_CATEGORIES)
        difficulty = c2.segmented_control("Difficulty", options=DIFFICULTY_LEVELS, default="Intermediate") or "Intermediate"
        num_q = c3.slider("Count", min_value=2, max_value=15, value=6)
        generate_clicked = c4.button("Generate", type="primary", icon=":material/quiz:", width="stretch")

    if generate_clicked:
        api_key = _require_api_key()
        if api_key:
            with st.spinner("Generating personalized interview questions..."):
                try:
                    llm = get_llm(api_key=api_key, model_name=get_gemini_model())
                    notes_docs = None
                    if st.session_state.vector_store is not None:
                        hint = f"{jd.job_title} {' '.join(jd.required_skills[:5])} interview questions"
                        notes_docs = retrieve_relevant_chunks(st.session_state.vector_store, hint, top_k=4)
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
                    st.toast(f"Generated {len(questions)} question(s)!", icon=":material/check_circle:")
                except Exception as exc:
                    st.error(get_friendly_error_message(exc))

    questions = st.session_state.interview_questions
    if not questions:
        st.caption("Select a category, difficulty, and count above, then click **Generate**.")
        return

    b1, b2, b3 = st.columns([1.9, 1, 1], vertical_alignment="center")
    unique_cats = sorted({q.category for q in questions})
    cat_filter = (
        b1.pills("Filter", options=["All"] + unique_cats, default="All", label_visibility="collapsed")
        if len(unique_cats) > 1
        else "All"
    )
    expand_all = b2.toggle("Show all answers", value=False)
    b3.download_button(
        "Download (.md)",
        data=questions_to_markdown(questions, jd.company_name, jd.job_title),
        file_name="prepsync_interview_questions.md",
        mime="text/markdown",
        icon=":material/download:",
        width="stretch",
    )

    visible_qs = [q for q in questions if cat_filter in (None, "All") or q.category == cat_filter]
    for idx, q in enumerate(visible_qs, start=1):
        ev_cls = "ps-chip-green" if q.evidence_type == "Documented Previous Question" else "ps-chip-accent"
        ev_label = "Documented" if q.evidence_type == "Documented Previous Question" else "Predicted"
        with st.container(border=True):
            st.html(
                f"""
                <div class="ps-chip-group" style="margin-bottom:0.45rem;">
                    <span class="ps-chip {ev_cls}">{_esc(ev_label)}</span>
                    <span class="ps-chip">{_esc(q.category)}</span>
                    <span class="ps-chip ps-chip-amber">{_esc(q.difficulty)}</span>
                    <span class="ps-chip">{_esc(q.topic)}</span>
                </div>
                <div style="font-size:1.02rem;font-weight:700;color:#F8FAFC;margin-bottom:0.2rem;">Q{idx}. {_esc(q.question)}</div>
                """
            )
            if q.relevance:
                st.caption(f"Why it matters: {q.relevance}")
            with st.expander("Reveal suggested answer", expanded=expand_all, icon=":material/visibility:"):
                st.markdown(q.suggested_answer)
                if q.key_points:
                    st.markdown("**Key points to remember:**")
                    for pt in q.key_points:
                        st.write(f"- {pt}")


# ---------------------------------------------------------------------------
# Page 6: RAG Study Chat Assistant
# ---------------------------------------------------------------------------


def _render_study_sources(sources: list[dict[str, Any]], cited_ids: list[int]) -> None:
    if not sources:
        return
    cited_set = set(cited_ids)
    with st.expander(f"Source references ({len(sources)} retrieved · {len(cited_set)} cited)", icon=":material/source:"):
        st.caption("Source IDs are generated strictly from FAISS chunk metadata — never invented by the LLM.")
        for ref in sources:
            sid = ref["source_id"]
            cls = "ps-chip-green" if sid in cited_set else "ps-chip"
            label = "Cited by model" if sid in cited_set else "Retrieved"
            page_part = f" · Page {ref['page']}" if ref.get("page") is not None else ""
            with st.container(border=True):
                st.html(
                    f"""
                    <div class="ps-chip-group" style="margin-bottom:0.3rem;">
                        <span class="ps-chip ps-chip-accent">Source {sid}</span>
                        <span class="ps-chip {cls}">{label}</span>
                        <span class="ps-chip">{_esc(ref['source_name'])}{_esc(page_part)}</span>
                        <span class="ps-chip">{_esc(ref['chunk_id'])}</span>
                    </div>
                    """
                )
                st.caption(ref["content"])


def _render_chat_entry(msg: dict[str, Any], is_latest: bool, msg_idx: int) -> None:
    st.markdown(msg["content"])

    if msg.get("general_knowledge_note"):
        with st.container(border=True):
            st.html('<span class="ps-chip ps-chip-amber" style="margin-bottom:0.45rem;">General knowledge — NOT from uploaded study notes</span>')
            st.markdown(msg["general_knowledge_note"])

    meta = []
    if msg.get("response_time") is not None:
        meta.append(f":material/timer: {msg['response_time']:.2f}s")
    if msg.get("retrieved_count") is not None:
        meta.append(f":material/layers: {msg['retrieved_count']} chunk(s)")
    if msg.get("explanation_mode"):
        meta.append(msg["explanation_mode"])
    if meta:
        st.caption("  ·  ".join(meta))

    if msg.get("standalone_query") and msg.get("question") and msg["standalone_query"].lower() != msg["question"].lower():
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


def render_study_chat_page() -> None:
    kb_ready = st.session_state.vector_store is not None
    top_k = int(st.session_state.top_k)

    _render_hero(
        kicker="Retrieval-Augmented Generation",
        title="AI study assistant",
        subtitle="Answers are grounded in your uploaded PDF/TXT/Markdown notes using local MiniLM embeddings and FAISS similarity search.",
        chips=[
            (f"KB: {len(st.session_state.study_chunks)} chunks" if kb_ready else "KB empty", "ps-chip-green" if kb_ready else "ps-chip-amber"),
            (f"Top-k: {top_k}", "ps-chip"),
        ],
    )

    with st.container(border=True):
        c_mode, c_opt, c_clear = st.columns([2, 1.8, 0.8], vertical_alignment="bottom")
        explanation_mode = c_mode.selectbox("Explanation mode", options=EXPLANATION_MODES, index=0)
        allow_general = c_opt.toggle(
            "Allow general-knowledge supplement",
            value=False,
            help="When uploaded notes lack info, show a separate uncited general-knowledge section.",
        )
        if c_clear.button("Clear chat", icon=":material/delete_outline:", width="stretch", disabled=not st.session_state.chat_messages):
            st.session_state.chat_messages = []
            st.session_state.pending_study_prompt = None
            st.rerun()

    if not kb_ready and not allow_general:
        with st.container(border=True):
            st.markdown("#### Index your study notes to start grounded RAG chat")
            st.caption("Upload notes on the Setup page and click **Index study materials in FAISS**, or enable the general-knowledge toggle above.")
            if st.button("Add study notes", type="primary", icon=":material/library_add:"):
                go_to_page("Setup & Upload")
        return

    if not st.session_state.chat_messages:
        with st.container(border=True):
            st.markdown('<div class="ps-section-title">Suggested prompts to try</div>', unsafe_allow_html=True)
            picked = st.pills("Starter prompts", options=SUGGESTED_STUDY_QUESTIONS, label_visibility="collapsed")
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
                _render_chat_entry(msg, is_latest=(idx == total_msgs - 1), msg_idx=idx)

    prompt = st.chat_input("Ask a question about your study materials...")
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
            with st.spinner("Searching study notes and generating answer..."):
                try:
                    llm = get_llm(api_key=api_key, model_name=get_gemini_model())
                    resume = st.session_state.resume_analysis
                    jd = st.session_state.jd_analysis
                    company = (jd.company_name if jd else "") or st.session_state.company_name
                    role = (jd.job_title if jd else "") or st.session_state.job_role
                    profile_summary = summarize_profile_for_prompt(resume) if resume else ""
                    jd_summary = summarize_jd_for_prompt(jd) if jd else ""

                    res = answer_study_question(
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
                        "content": res.answer,
                        "general_knowledge_note": res.general_knowledge_note,
                        "question": prompt,
                        "sources": res.sources,
                        "cited_source_ids": res.cited_source_ids,
                        "retrieved_count": res.retrieved_count,
                        "response_time": res.response_time,
                        "standalone_query": res.standalone_query,
                        "explanation_mode": res.explanation_mode,
                    }
                    st.session_state.chat_messages.append(assistant_msg)
                    _render_chat_entry(assistant_msg, is_latest=True, msg_idx=len(st.session_state.chat_messages) - 1)
                except Exception as exc:
                    err_text = get_friendly_error_message(exc)
                    st.error(err_text, icon=":material/error:")
                    st.session_state.chat_messages.append({"role": "assistant", "content": err_text})


# ---------------------------------------------------------------------------
# Page 7: Mock Interview Practice Studio
# ---------------------------------------------------------------------------


def render_mock_interview_page() -> None:
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    _render_hero(
        kicker="Practice studio (optional)",
        title="AI mock interview",
        subtitle="Practice structured written answers and receive instant coaching feedback. Scores are practice-only assessments — never actual hiring evaluations.",
    )

    if resume is None or jd is None or gap is None:
        with st.container(border=True):
            st.markdown("#### Profile analysis required")
            st.caption("Analyze your resume and job description on Setup first.")
            if st.button("Go to Setup & Upload", type="primary", icon=":material/cloud_upload:"):
                go_to_page("Setup & Upload")
        return

    if st.session_state.mock_history:
        scores = [item["feedback"].practice_score for item in st.session_state.mock_history]
        avg_score = sum(scores) / len(scores)
        with st.container(horizontal=True):
            st.metric("Questions answered", len(scores), border=True)
            st.metric("Avg practice score", f"{avg_score:.1f} / 10", border=True)
            st.metric(
                "Latest score",
                f"{scores[-1]} / 10",
                border=True,
                chart_data=scores if len(scores) >= 2 else None,
                chart_type="line",
            )

    with st.container(border=True):
        c_type, c_btn = st.columns([2.2, 1], vertical_alignment="bottom")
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
            st.html(
                f"""
                <div class="ps-chip-group" style="margin-bottom:0.45rem;">
                    <span class="ps-chip ps-chip-accent">{_esc(current_q.category)}</span>
                    <span class="ps-chip">{_esc(current_q.topic)}</span>
                </div>
                <div style="font-size:1.12rem;font-weight:700;color:#F8FAFC;">{_esc(current_q.question)}</div>
                """
            )
            if current_q.hint:
                with st.expander("Show hint", icon=":material/lightbulb:"):
                    st.caption(current_q.hint)

        with st.form("mock_answer_form", clear_on_submit=False):
            student_answer = st.text_area(
                "Your written answer",
                height=145,
                placeholder="Write how you would explain this clearly during an interview...",
            )
            submitted = st.form_submit_button("Submit answer for feedback", type="primary", icon=":material/send:")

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
            st.html(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;">
                    <span style="font-size:1.02rem;font-weight:700;color:#F8FAFC;">Coaching Feedback</span>
                    <span class="ps-chip ps-chip-accent">Practice assessment: {fb.practice_score} / 10</span>
                </div>
                """
            )
            st.progress(fb.practice_score / 10.0)
            f1, f2, f3 = st.columns(3)
            with f1:
                with st.container(border=True, height="stretch"):
                    st.markdown('<div class="ps-section-title">Technical correctness</div>', unsafe_allow_html=True)
                    st.write(fb.technical_correctness)
            with f2:
                with st.container(border=True, height="stretch"):
                    st.markdown('<div class="ps-section-title">Completeness</div>', unsafe_allow_html=True)
                    st.write(fb.completeness)
            with f3:
                with st.container(border=True, height="stretch"):
                    st.markdown('<div class="ps-section-title">Clarity</div>', unsafe_allow_html=True)
                    st.write(fb.clarity)

            if fb.missing_points:
                st.markdown("**Missing points**")
                for pt in fb.missing_points:
                    st.write(f"- {pt}")
            if fb.improvement_suggestions:
                st.markdown("**Improvement suggestions**")
                for s in fb.improvement_suggestions:
                    st.write(f"- {s}")
            if fb.improved_answer:
                with st.expander("View improved interview-ready answer", icon=":material/auto_awesome:"):
                    st.markdown(fb.improved_answer)

    if st.session_state.mock_history:
        history_df = pd.DataFrame(
            [
                {
                    "Round": idx,
                    "Category": item["category"],
                    "Question": item["question"],
                    "Practice score": item["feedback"].practice_score,
                }
                for idx, item in enumerate(st.session_state.mock_history, start=1)
            ]
        )
        with st.expander(f"Practice history ({len(st.session_state.mock_history)} round(s))", icon=":material/history:"):
            st.dataframe(
                history_df,
                hide_index=True,
                column_config={
                    "Practice score": st.column_config.ProgressColumn(
                        "Score (practice)",
                        format="%d / 10",
                        min_value=0,
                        max_value=10,
                    )
                },
            )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    init_session_state()
    _inject_design_system()
    page = render_sidebar()

    page_router = {
        "Overview": render_overview_page,
        "Setup & Upload": render_setup_page,
        "Skill Gap": render_skill_gap_page,
        "Roadmap": render_roadmap_page,
        "Questions": render_questions_page,
        "Study Chat": render_study_chat_page,
        "Mock Interview": render_mock_interview_page,
    }
    page_router[page]()


if __name__ == "__main__":
    main()
