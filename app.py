"""PrepSync AI — Personalized Placement Preparation Assistant.

Run locally with:
    python -m streamlit run app.py
"""

from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from config import (
    APP_NAME,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_HOURS_PER_DAY,
    DEFAULT_PREP_DAYS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DIFFICULTY_LEVELS,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
    EXPLANATION_MODES,
    MAX_CHUNK_OVERLAP,
    MAX_CHUNK_SIZE,
    MAX_HOURS_PER_DAY,
    MAX_PREP_DAYS,
    MAX_TOKENS_MOCK,
    MAX_TOKENS_PROFILE,
    MAX_TOKENS_QUESTIONS,
    MAX_TOKENS_RAG,
    MAX_TOKENS_ROADMAP,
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
from src.rag_chain import call_with_model_fallback, get_llm, stream_study_answer
from src.roadmap_generator import generate_preparation_roadmap
from src.skill_analyzer import analyze_skill_gap, analyze_skill_gap_deterministic, normalize_skill
from src.text_splitter import split_documents
from src.utils import (
    build_answer_markdown_export,
    compute_files_signature,
    compute_text_signature,
    get_friendly_error_message,
    is_valid_api_key,
    questions_to_markdown,
    record_perf_event,
    roadmap_to_csv,
    roadmap_to_markdown,
    sha256_bytes,
)
from src.vector_store import add_chunks_to_vector_store, create_vector_store, retrieve_relevant_chunks

# ---------------------------------------------------------------------------
# Page Configuration & Navigation
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=f"{APP_NAME} — Placement Preparation",
    page_icon=":material/menu_book:",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY_NAV: list[tuple[str, str]] = [
    ("Overview", ":material/space_dashboard:"),
    ("Resume Analysis", ":material/fact_check:"),
    ("Study Roadmap", ":material/calendar_today:"),
    ("Interview Questions", ":material/quiz:"),
    ("Study Assistant", ":material/forum:"),
    ("Mock Interview", ":material/assignment:"),
]
UTILITY_NAV: list[tuple[str, str]] = [
    ("Profile & Documents", ":material/folder_open:"),
]
ALL_NAV = PRIMARY_NAV + UTILITY_NAV
NAV_LABELS = [label for label, _ in ALL_NAV]


# ---------------------------------------------------------------------------
# Lightweight Session File Wrapper (preserves uploads across page switches)
# ---------------------------------------------------------------------------


class _StoredFile:
    """Stores uploaded bytes in session state so navigation never clears files."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


# ---------------------------------------------------------------------------
# Minimal, Maintainable Light Design System (Tokens + Layout Rules)
# ---------------------------------------------------------------------------

_LIGHT_CSS = """
<style>
:root {
    --ps-bg: #F8FAFC;
    --ps-surface: #FFFFFF;
    --ps-surface-muted: #F1F5F9;
    --ps-text: #111827;
    --ps-text-secondary: #475569;
    --ps-text-muted: #64748B;
    --ps-border: #E2E8F0;
    --ps-accent: #2563EB;
    --ps-accent-hover: #1D4ED8;
    --ps-accent-soft: #EFF6FF;
    --ps-success: #15803D;
    --ps-warning: #B45309;
    --ps-error: #DC2626;
}

.stApp {
    background-color: var(--ps-surface);
    color: var(--ps-text);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

header[data-testid="stHeader"] {
    background-color: rgba(255, 255, 255, 0.92);
    border-bottom: 1px solid transparent;
    height: 3rem;
}

footer { visibility: hidden; }

.block-container,
div[data-testid="stMainBlockContainer"] {
    padding-top: 4.75rem;
    padding-right: clamp(1.5rem, 3.5vw, 2.75rem);
    padding-left: clamp(1.5rem, 3.5vw, 2.75rem);
    padding-bottom: 3.5rem;
    max-width: 1180px;
    margin-left: auto;
    margin-right: auto;
}
@media (max-width: 768px) {
    .block-container,
    div[data-testid="stMainBlockContainer"] {
        padding-top: 4.1rem;
        padding-right: 1rem;
        padding-left: 1rem;
        padding-bottom: 3rem;
    }
}

div[data-testid="stBottom"] {
    background: var(--ps-surface);
    border-top: 1px solid var(--ps-border);
}
div[data-testid="stBottom"] > div {
    padding: 0.75rem clamp(1.25rem, 3vw, 2rem) 1rem clamp(1.25rem, 3vw, 2rem);
    max-width: 920px;
    margin-left: auto;
    margin-right: auto;
}

/* Sidebar: clean white rail, 240px expanded, collapse-safe */
section[data-testid="stSidebar"] {
    background-color: var(--ps-surface);
    border-right: 1px solid var(--ps-border);
}
section[data-testid="stSidebar"][aria-expanded="true"] {
    min-width: 240px;
    max-width: 256px;
}
section[data-testid="stSidebar"] div[data-testid="stSidebarHeader"] {
    padding: 0.75rem 1rem 0.25rem 1rem;
    min-height: auto;
}
section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
    padding: 0.25rem 0.75rem 1.25rem 0.75rem;
    overflow-x: hidden;
}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
    gap: 0.2rem;
}

/* Brand wordmark */
.ps-brand {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.25rem 0.45rem 0.85rem 0.45rem;
    border-bottom: 1px solid var(--ps-border);
    margin-bottom: 0.65rem;
}
.ps-brand-mark {
    width: 28px;
    height: 28px;
    border-radius: 6px;
    background-color: var(--ps-accent);
    color: #FFFFFF;
    font-size: 0.78rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.ps-brand-name {
    font-size: 20px;
    font-weight: 600;
    color: var(--ps-text);
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.ps-nav-section {
    font-size: 12px;
    font-weight: 500;
    color: var(--ps-text-muted);
    padding: 0.55rem 0.55rem 0.25rem 0.55rem;
}

/* Sidebar buttons: calm, compact, Notion/Linear-style active highlight */
section[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start;
    text-align: left;
    min-height: 36px;
    padding: 0.35rem 0.65rem;
    border-radius: 6px;
    font-size: 13.5px;
    font-weight: 500;
    border: 1px solid transparent;
    background: transparent;
    color: var(--ps-text-secondary);
    box-shadow: none;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background-color: var(--ps-bg);
    color: var(--ps-text);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: var(--ps-accent-soft);
    color: var(--ps-accent);
    font-weight: 600;
    border-color: transparent;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background-color: #DBEAFE;
    color: var(--ps-accent-hover);
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background-color: var(--ps-surface);
    color: var(--ps-error);
    border: 1px solid var(--ps-border);
    justify-content: center;
    font-size: 13px;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background-color: #FEF2F2;
    border-color: #FECACA;
}

/* Minimal sidebar footer status */
.ps-sb-meta {
    border-top: 1px solid var(--ps-border);
    margin-top: 0.9rem;
    padding: 0.75rem 0.45rem 0.4rem 0.45rem;
    font-size: 12.5px;
    color: var(--ps-text-muted);
    line-height: 1.5;
}
.ps-sb-meta strong { color: var(--ps-text); font-weight: 500; }

/* Minimal top page header */
.ps-page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1.25rem;
    padding-top: 0.35rem;
    padding-bottom: 1.15rem;
    margin-bottom: 1.6rem;
    border-bottom: 1px solid var(--ps-border);
    flex-wrap: wrap;
}
.ps-breadcrumb {
    font-size: 12.5px;
    color: var(--ps-text-muted);
    margin-bottom: 0.2rem;
}
.ps-page-title {
    font-size: 26px;
    font-weight: 600;
    color: var(--ps-text);
    line-height: 1.25;
    margin: 0;
    letter-spacing: -0.015em;
}
.ps-page-desc {
    font-size: 14px;
    color: var(--ps-text-secondary);
    margin: 0.25rem 0 0 0;
    line-height: 1.45;
}
.ps-header-meta {
    text-align: right;
    font-size: 13px;
    color: var(--ps-text-secondary);
    line-height: 1.45;
}
.ps-header-meta strong { color: var(--ps-text); font-weight: 500; }

/* Typography helpers */
.ps-section-heading {
    font-size: 17px;
    font-weight: 600;
    color: var(--ps-text);
    margin: 0.25rem 0 0.65rem 0;
    line-height: 1.3;
}
.ps-subtle-heading {
    font-size: 14px;
    font-weight: 500;
    color: var(--ps-text);
    margin: 0 0 0.35rem 0;
}
.ps-rule {
    height: 1px;
    background-color: var(--ps-border);
    margin: 1.25rem 0;
}

/* Compact neutral KPI row */
.ps-kpi-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
}
@media (max-width: 860px) {
    .ps-kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.ps-kpi-box {
    background-color: var(--ps-surface);
    border: 1px solid var(--ps-border);
    border-radius: 8px;
    padding: 0.9rem 1rem;
}
.ps-kpi-label {
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ps-text-muted);
    margin-bottom: 0.3rem;
}
.ps-kpi-value {
    font-size: 22px;
    font-weight: 600;
    color: var(--ps-text);
    line-height: 1.2;
}
.ps-kpi-note {
    font-size: 12px;
    color: var(--ps-text-muted);
    margin-top: 0.25rem;
}

/* Clean semantic status text (non-color indicator + subtle hue) */
.ps-status {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 12.5px;
    font-weight: 500;
}
.ps-status-ok { color: var(--ps-success); }
.ps-status-warn { color: var(--ps-warning); }
.ps-status-err { color: var(--ps-error); }
.ps-status-muted { color: var(--ps-text-muted); }
.ps-status-accent { color: var(--ps-accent); }

/* Primary & secondary button discipline */
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
    background-color: var(--ps-accent);
    color: #FFFFFF;
    border: 1px solid var(--ps-accent);
    border-radius: 6px;
    font-weight: 500;
    min-height: 38px;
    box-shadow: none;
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
    background-color: var(--ps-accent-hover);
    border-color: var(--ps-accent-hover);
}
.stButton > button[kind="secondary"],
.stFormSubmitButton > button[kind="secondary"],
.stDownloadButton > button {
    background-color: var(--ps-surface);
    color: var(--ps-text);
    border: 1px solid var(--ps-border);
    border-radius: 6px;
    font-weight: 500;
    min-height: 38px;
    box-shadow: none;
}
.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
    background-color: var(--ps-bg);
    border-color: #CBD5E1;
}

/* Clean dashed upload dropzone */
div[data-testid="stFileUploaderDropzone"] {
    background-color: var(--ps-bg);
    border: 1px dashed #CBD5E1;
    border-radius: 8px;
    padding: 0.9rem 1rem;
}

/* Subtle bordered container (used sparingly) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid var(--ps-border);
    border-radius: 8px;
    background-color: var(--ps-surface);
    box-shadow: none;
}

/* Clean horizontal progress bar */
div[data-testid="stProgress"] > div > div > div > div {
    background-color: var(--ps-accent);
}

/* Clean rows for roadmap / question / overview lists */
.ps-list-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    padding: 0.75rem 0;
    border-bottom: 1px solid var(--ps-border);
}
.ps-list-row:last-child { border-bottom: none; }
.ps-row-title {
    font-size: 14px;
    font-weight: 500;
    color: var(--ps-text);
    margin: 0;
    line-height: 1.4;
}
.ps-row-meta {
    font-size: 12.5px;
    color: var(--ps-text-muted);
    margin-top: 0.15rem;
}
.ps-row-side {
    font-size: 12.5px;
    color: var(--ps-text-secondary);
    white-space: nowrap;
    flex-shrink: 0;
    text-align: right;
}

/* Question row typography */
.ps-q-header {
    padding-top: 0.85rem;
    border-top: 1px solid var(--ps-border);
    margin-top: 0.25rem;
}
.ps-q-meta {
    font-size: 12.5px;
    color: var(--ps-text-muted);
    margin-bottom: 0.25rem;
}
.ps-q-text {
    font-size: 15px;
    font-weight: 500;
    color: var(--ps-text);
    line-height: 1.45;
    margin-bottom: 0.3rem;
}

/* Chat area: comfortable reading width, neutral user bubbles, pure white assistant */
.ps-chat-shell { max-width: 820px; }
div[data-testid="stChatMessage"] {
    padding: 0.85rem 1rem;
    border-radius: 8px;
    border: 1px solid transparent;
    background-color: var(--ps-surface);
}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: var(--ps-surface-muted);
    border-color: var(--ps-border);
}
.ps-source-item {
    border-top: 1px solid var(--ps-border);
    padding: 0.65rem 0;
}
.ps-source-item:first-child { border-top: none; }

/* Inline focus ring for accessibility */
button:focus-visible,
input:focus-visible,
textarea:focus-visible,
select:focus-visible {
    outline: 2px solid var(--ps-accent) !important;
    outline-offset: 1px !important;
}
</style>
"""


def _esc(text: Any) -> str:
    return html.escape(str(text or ""))


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _render_page_header(title: str, subtitle: str) -> None:
    """Compact breadcrumb + page title + active role context (no hero banner)."""
    jd = st.session_state.jd_analysis
    company = (jd.company_name if jd and jd.company_name else "") or st.session_state.company_name
    role = (jd.job_title if jd and jd.job_title else "") or st.session_state.job_role
    profile_ok = st.session_state.resume_analysis is not None

    if company or role:
        role_line = " · ".join(x for x in (company, role) if x)
        target_html = f"<strong>{_esc(role_line)}</strong>"
    else:
        target_html = "No target role selected"

    status_html = (
        '<span class="ps-status ps-status-ok">● Profile analyzed</span>'
        if profile_ok
        else '<span class="ps-status ps-status-muted">○ Profile not analyzed</span>'
    )
    st.html(
        f"""
        <div class="ps-page-header">
            <div>
                <div class="ps-breadcrumb">{_esc(APP_NAME)} / {_esc(title)}</div>
                <h1 class="ps-page-title">{_esc(title)}</h1>
                <p class="ps-page-desc">{_esc(subtitle)}</p>
            </div>
            <div class="ps-header-meta">
                <div>{target_html}</div>
                <div>{status_html}</div>
            </div>
        </div>
        """
    )


def _render_kpi_row(items: list[tuple[str, str, str]]) -> None:
    """Four compact neutral metrics with subtle 1px borders."""
    cells = "".join(
        f"""
        <div class="ps-kpi-box">
            <div class="ps-kpi-label">{_esc(label)}</div>
            <div class="ps-kpi-value">{_esc(value)}</div>
            <div class="ps-kpi-note">{_esc(note)}</div>
        </div>
        """
        for label, value, note in items
    )
    st.html(f'<div class="ps-kpi-row">{cells}</div>')


def _render_rule() -> None:
    st.html('<div class="ps-rule"></div>')


def _find_resume_evidence(skill: str, resume: Any) -> str:
    """Return concise factual evidence of where a skill appears on the resume."""
    if resume is None:
        return "—"
    target = normalize_skill(skill)
    hits: list[str] = []
    if any(normalize_skill(s) == target for s in resume.technical_skills):
        hits.append("Skills section")
    for p in resume.projects:
        if any(normalize_skill(t) == target for t in p.technologies):
            hits.append(f"Project: {p.name}")
    if not hits:
        return "Not found in resume"
    return "; ".join(hits[:2])


# ---------------------------------------------------------------------------
# Cached Resources & Session State (unchanged backend behavior)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading local embedding model (first run only)...")
def get_cached_embeddings(
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> Any:
    return load_embedding_model(model_name=model_name, batch_size=batch_size)


@st.cache_resource(show_spinner=False)
def _get_cached_llm_resource(
    model_name: str,
    temperature: float,
    max_output_tokens: int,
    streaming: bool,
    key_fingerprint: str,
) -> Any:
    _ = key_fingerprint
    return get_llm(
        api_key=get_google_api_key(),
        model_name=model_name,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        streaming=streaming,
    )


def get_reusable_llm(
    max_output_tokens: int = MAX_TOKENS_RAG,
    streaming: bool = False,
    temperature: float = DEFAULT_TEMPERATURE,
    model_name: str | None = None,
) -> Any:
    api_key = get_google_api_key()
    key_hash = sha256_bytes(api_key.encode("utf-8"))[:12]
    return _get_cached_llm_resource(
        model_name=(model_name or get_gemini_model()).strip(),
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        streaming=streaming,
        key_fingerprint=key_hash,
    )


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
        "jd_input_mode": "Paste text",
        "study_file_objs": [],
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "top_k": DEFAULT_TOP_K,
        "resume_analysis": None,
        "jd_analysis": None,
        "skill_gap": None,
        "profile_signature": None,
        "resume_text_cache": {},
        "jd_text_cache": {},
        "roadmap": None,
        "roadmap_signature": None,
        "roadmap_completed": {},
        "interview_questions": [],
        "questions_meta": None,
        "vector_store": None,
        "study_chunks": [],
        "study_sources": [],
        "study_pages": 0,
        "study_signature": None,
        "study_doc_cache": {},
        "study_index_config": None,
        "perf_log": [],
        "chat_messages": [],
        "pending_study_prompt": None,
        "mock_history": [],
        "mock_current_q": None,
        "mock_current_type": MOCK_INTERVIEW_TYPES[0],
        "mock_last_feedback": None,
        "upload_reset_counter": 0,
        "confirm_reset": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def go_to_page(page_label: str) -> None:
    if page_label in NAV_LABELS:
        st.session_state.pending_page = page_label
        st.rerun()


def invalidate_dependent_outputs() -> None:
    st.session_state.roadmap = None
    st.session_state.roadmap_signature = None
    st.session_state.roadmap_completed = {}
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
    st.session_state.jd_input_mode = "Paste text"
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
            "Google Gemini API key is not configured. Copy `.env.example` to `.env`, set "
            "`GOOGLE_API_KEY`, and restart the application.",
            icon=":material/key:",
        )
        return None
    return key


# ---------------------------------------------------------------------------
# Charts (Neutral Slate + Single #2563EB Blue Accent)
# ---------------------------------------------------------------------------


def _build_skill_overview_chart(gap: Any) -> alt.Chart:
    data = pd.DataFrame(
        [
            {"Category": "Matched required", "Count": len(gap.matched_required_skills), "Series": "Matched"},
            {"Category": "Missing required", "Count": len(gap.missing_required_skills), "Series": "To prepare"},
            {"Category": "Matched preferred", "Count": len(gap.matched_preferred_skills), "Series": "Preferred matched"},
            {"Category": "Missing preferred", "Count": len(gap.missing_preferred_skills), "Series": "Preferred gap"},
        ]
    )
    scale = alt.Scale(
        domain=["Matched", "To prepare", "Preferred matched", "Preferred gap"],
        range=["#15803D", "#B45309", "#2563EB", "#94A3B8"],
    )
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, size=20)
        .encode(
            x=alt.X(
                "Count:Q",
                title="Skills",
                axis=alt.Axis(tickMinStep=1, gridColor="#E2E8F0", labelColor="#64748B", titleColor="#64748B", domainColor="#E2E8F0"),
            ),
            y=alt.Y(
                "Category:N",
                sort=None,
                title=None,
                axis=alt.Axis(labelColor="#334155", domainColor="transparent", ticks=False),
            ),
            color=alt.Color("Series:N", scale=scale, legend=None),
            tooltip=["Category:N", "Count:Q"],
        )
        .properties(height=168, background="#FFFFFF")
        .configure_view(strokeWidth=0)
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
        .mark_bar(color="#2563EB", cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=28)
        .encode(
            x=alt.X("Day:N", sort=list(df["Day"]), title=None, axis=alt.Axis(labelAngle=0, labelColor="#475569", domainColor="#E2E8F0")),
            y=alt.Y(
                "Hours:Q",
                title="Hours",
                scale=alt.Scale(domain=[0, max(roadmap.hours_per_day * 1.2, df["Hours"].max() * 1.2, 1)]),
                axis=alt.Axis(gridColor="#E2E8F0", labelColor="#64748B", titleColor="#64748B"),
            ),
            tooltip=["Day:N", alt.Tooltip("Hours:Q", format=".1f"), alt.Tooltip("Limit:Q", title="Daily limit", format=".1f")],
        )
    )
    limit_rule = (
        alt.Chart(pd.DataFrame({"Limit": [roadmap.hours_per_day]}))
        .mark_rule(color="#64748B", strokeDash=[4, 4], size=1.5)
        .encode(y="Limit:Q")
    )
    return (bars + limit_rule).properties(height=185, background="#FFFFFF").configure_view(strokeWidth=0)


# ---------------------------------------------------------------------------
# Backend Action Handlers (Preserving All Optimizations & Caching)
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
        st.warning("Upload a student resume (PDF or TXT) before running analysis.")
        return
    if jd_file is None and not (jd_pasted or "").strip():
        st.warning("Upload a job description file or paste the job description text.")
        return

    sig = compute_files_signature([resume_file, jd_file], company_name.strip(), job_role.strip(), (jd_pasted or "").strip())
    if st.session_state.profile_signature == sig and st.session_state.resume_analysis is not None:
        record_perf_event(st.session_state.perf_log, "Profile analysis", 0.0, llm_calls=0, cache_status="HIT")
        st.info("Profile analysis is already up to date for these inputs (0 LLM calls).")
        return

    t_start = time.perf_counter()
    with st.status("Analyzing resume and job description...", expanded=False) as status:
        try:
            t_ext = time.perf_counter()
            r_hash = sha256_bytes(resume_file.getvalue())
            if r_hash in st.session_state.resume_text_cache:
                resume_text = st.session_state.resume_text_cache[r_hash]
                r_lbl = "cached"
            else:
                st.write("Reading resume and redacting contact identifiers...")
                resume_text = extract_resume_text(resume_file, redact_pii=True)
                st.session_state.resume_text_cache[r_hash] = resume_text
                r_lbl = "parsed"

            if jd_file is not None:
                j_hash = sha256_bytes(jd_file.getvalue())
                if j_hash in st.session_state.jd_text_cache:
                    jd_text = st.session_state.jd_text_cache[j_hash]
                    j_lbl = "cached"
                else:
                    st.write("Reading job description file...")
                    jd_text = extract_jd_text(uploaded_file=jd_file, pasted_text="")
                    st.session_state.jd_text_cache[j_hash] = jd_text
                    j_lbl = "parsed"
            else:
                jd_text = extract_jd_text(uploaded_file=None, pasted_text=jd_pasted)
                j_lbl = "pasted"
            ext_ms = (time.perf_counter() - t_ext) * 1000.0

            st.write("Extracting resume and job requirements concurrently...")
            t_llm = time.perf_counter()
            primary_model = get_gemini_model()
            (resume_analysis, jd_analysis), used_model = call_with_model_fallback(
                operation=lambda model_llm: analyze_resume_and_jd(
                    resume_text=resume_text,
                    jd_text=jd_text,
                    llm=model_llm,
                    company_name=company_name,
                    job_role=job_role,
                ),
                llm_factory=lambda m: get_reusable_llm(max_output_tokens=MAX_TOKENS_PROFILE, model_name=m),
                primary_model=primary_model,
            )
            active_llm = get_reusable_llm(max_output_tokens=MAX_TOKENS_PROFILE, model_name=used_model)
            if used_model != primary_model:
                st.write(f"Note: `{primary_model}` was busy — switched automatically to `{used_model}`.")
            llm_ms = (time.perf_counter() - t_llm) * 1000.0

            st.write("Calculating skill coverage and recommendations...")
            t_sg = time.perf_counter()
            skill_gap = analyze_skill_gap_deterministic(resume_analysis, jd_analysis)
            recs_warning = ""
            try:
                from src.skill_analyzer import enrich_skill_gap_with_recommendations
                skill_gap, _ = call_with_model_fallback(
                    operation=lambda model_llm: enrich_skill_gap_with_recommendations(
                        skill_gap, resume_analysis, jd_analysis, model_llm
                    ),
                    llm_factory=lambda m: get_reusable_llm(max_output_tokens=MAX_TOKENS_PROFILE, model_name=m),
                    primary_model=used_model,
                )
                sg_calls = 1
            except Exception as rec_exc:
                # Keep deterministic skill gap results even if optional qualitative advice hits a 503/504 spike.
                sg_calls = 0
                recs_warning = get_friendly_error_message(rec_exc)
            _ = active_llm
            sg_ms = (time.perf_counter() - t_sg) * 1000.0

            st.session_state.resume_analysis = resume_analysis
            st.session_state.jd_analysis = jd_analysis
            st.session_state.skill_gap = skill_gap
            st.session_state.profile_signature = sig
            if not st.session_state.company_name and jd_analysis.company_name:
                st.session_state.company_name = jd_analysis.company_name
            if not st.session_state.job_role and jd_analysis.job_title:
                st.session_state.job_role = jd_analysis.job_title
            invalidate_dependent_outputs()

            total_ms = (time.perf_counter() - t_start) * 1000.0
            record_perf_event(st.session_state.perf_log, "Text extraction", ext_ms, cache_status=f"{r_lbl}/{j_lbl}")
            record_perf_event(st.session_state.perf_log, "Parallel Resume+JD", llm_ms, llm_calls=2, cache_status="MISS")
            record_perf_event(st.session_state.perf_log, "Skill gap + advice", sg_ms, llm_calls=sg_calls, cache_status="MISS")
            status.update(label=f"Analysis completed in {total_ms / 1000:.2f}s", state="complete")
            if recs_warning:
                st.warning(
                    f"Skill coverage and gaps are ready, but qualitative recommendations could not be generated right now: {recs_warning}"
                )
        except Exception as exc:
            status.update(label="Analysis failed", state="error")
            st.error(get_friendly_error_message(exc))


def process_study_materials() -> None:
    study_files = st.session_state.study_file_objs
    chunk_size = int(st.session_state.chunk_size)
    chunk_overlap = int(st.session_state.chunk_overlap)

    if not study_files:
        st.warning("Upload at least one PDF, TXT, or Markdown study document.")
        return
    if chunk_overlap >= chunk_size:
        st.error("Chunk overlap must be smaller than chunk size.")
        return

    index_cfg = (EMBEDDING_MODEL_NAME, chunk_size, chunk_overlap)
    sig = compute_files_signature(study_files, *index_cfg)
    if st.session_state.vector_store is not None and st.session_state.study_signature == sig:
        record_perf_event(st.session_state.perf_log, "Study KB indexing", 0.0, cache_status="HIT")
        st.info("Study materials are already indexed (unchanged files skipped).")
        return

    t_start = time.perf_counter()
    with st.status("Updating study material index...", expanded=False) as status:
        cfg_changed = st.session_state.study_index_config != index_cfg
        doc_cache: dict[str, dict[str, Any]] = {} if cfg_changed else dict(st.session_state.study_doc_cache)
        previous_hashes = set(doc_cache.keys())

        current_entries: list[tuple[str, Any]] = []
        seen_hashes: set[str] = set()
        for f in study_files:
            f_hash = sha256_bytes(f.getvalue())
            if f_hash in seen_hashes:
                continue
            seen_hashes.add(f_hash)
            current_entries.append((f_hash, f))

        current_hashes = {h for h, _ in current_entries}
        removed_hashes = previous_hashes - current_hashes
        new_files = [(h, f) for h, f in current_entries if h not in doc_cache]

        new_chunks_all: list[Any] = []
        if new_files:
            st.write(f"Processing {len(new_files)} new document(s)...")
            for h, f in new_files:
                file_res = ingest_study_materials([f])
                for err in file_res.errors:
                    st.warning(err)
                if not file_res.documents:
                    continue
                chunks = split_documents(file_res.documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                if chunks:
                    for idx, ch in enumerate(chunks, start=1):
                        ch.metadata["chunk_id"] = f"{h[:6]}-c{idx:03d}"
                        ch.metadata["doc_hash"] = h
                    doc_cache[h] = {"name": f.name, "pages": file_res.total_pages, "chunks": chunks}
                    new_chunks_all.extend(chunks)

        kept_hashes = [h for h, _ in current_entries if h in doc_cache]
        if not kept_hashes:
            status.update(label="No readable study materials found", state="error")
            st.error("Could not extract readable text from uploaded study files.")
            return

        t_emb = time.perf_counter()
        try:
            embeddings = get_cached_embeddings(EMBEDDING_MODEL_NAME, EMBEDDING_BATCH_SIZE)
        except Exception as exc:
            status.update(label="Embedding model failed to load", state="error")
            st.error(get_friendly_error_message(exc))
            return

        all_chunks: list[Any] = []
        all_sources: list[str] = []
        total_pages = 0
        for h in kept_hashes:
            entry = doc_cache[h]
            all_chunks.extend(entry["chunks"])
            all_sources.append(entry["name"])
            total_pages += entry["pages"]

        try:
            if not cfg_changed and not removed_hashes and st.session_state.vector_store is not None:
                st.write(f"Appending {len(new_chunks_all)} new chunk(s) to FAISS...")
                vector_store = add_chunks_to_vector_store(st.session_state.vector_store, new_chunks_all, embeddings)
                mode_lbl = "INCREMENTAL"
            else:
                st.write(f"Indexing {len(all_chunks)} chunk(s) in FAISS...")
                vector_store = create_vector_store(all_chunks, embeddings)
                mode_lbl = "REBUILD"
        except Exception as exc:
            status.update(label="Indexing failed", state="error")
            st.error(get_friendly_error_message(exc))
            return

        emb_ms = (time.perf_counter() - t_emb) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        st.session_state.vector_store = vector_store
        st.session_state.study_doc_cache = {h: doc_cache[h] for h in kept_hashes}
        st.session_state.study_index_config = index_cfg
        st.session_state.study_chunks = all_chunks
        st.session_state.study_sources = all_sources
        st.session_state.study_pages = total_pages
        st.session_state.study_signature = sig
        if cfg_changed or removed_hashes:
            st.session_state.chat_messages = []
            st.session_state.pending_study_prompt = None

        record_perf_event(st.session_state.perf_log, f"FAISS {mode_lbl.lower()} ({len(new_chunks_all)} new)", emb_ms, cache_status=mode_lbl)
        status.update(label=f"Indexed {len(all_sources)} file(s), {len(all_chunks)} chunks in {total_ms / 1000:.2f}s", state="complete")


# ---------------------------------------------------------------------------
# Sidebar (Clean 240px White Navigation Rail)
# ---------------------------------------------------------------------------


def render_sidebar() -> str:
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
                <span class="ps-brand-mark">P</span>
                <span class="ps-brand-name">{_esc(APP_NAME)}</span>
            </div>
            """
        )

        st.html('<div class="ps-nav-section">Workspace</div>')
        for label, icon in PRIMARY_NAV:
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

        st.html('<div class="ps-nav-section">Configuration</div>')
        for label, icon in UTILITY_NAV:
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

        api_ready = is_valid_api_key(get_google_api_key())
        kb_count = len(st.session_state.study_sources)
        chunk_count = len(st.session_state.study_chunks)
        api_text = "Configured" if api_ready else "Missing key"
        api_cls = "ps-status-ok" if api_ready else "ps-status-warn"
        kb_text = f"{kb_count} file(s), {chunk_count} chunks" if kb_count else "Not indexed"

        st.html(
            f"""
            <div class="ps-sb-meta">
                <div>API status: <span class="ps-status {api_cls}">{_esc(api_text)}</span></div>
                <div>Model: <strong>{_esc(get_gemini_model())}</strong></div>
                <div>Study notes: <strong>{_esc(kb_text)}</strong></div>
            </div>
            """
        )

        with st.expander("Settings & diagnostics", icon=":material/settings:"):
            st.caption(PRIVACY_NOTICE)
            if st.session_state.perf_log:
                st.dataframe(pd.DataFrame(st.session_state.perf_log[-8:]), hide_index=True)
            else:
                st.caption("No timed operations recorded yet.")

        if not st.session_state.confirm_reset:
            if st.button("Reset workspace", type="secondary", width="stretch", key="req_reset_btn"):
                st.session_state.confirm_reset = True
                st.rerun()
        else:
            st.caption("Clear all uploaded documents, analysis, roadmap, and chat history?")
            rc1, rc2 = st.columns(2)
            if rc1.button("Cancel", type="secondary", width="stretch", key="cancel_reset_btn"):
                st.session_state.confirm_reset = False
                st.rerun()
            if rc2.button("Confirm", type="primary", width="stretch", key="confirm_reset_btn"):
                reset_application()
                st.rerun()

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

    subtitle = (
        f"Tracking preparation for {role} at {company} with {total_hrs:.1f} available study hours."
        if (company or role)
        else "Upload a resume and job description to generate a structured placement preparation workspace."
    )
    _render_page_header("Overview", subtitle)

    if gap is not None:
        cov_val = f"{gap.required_skill_coverage:.1f}%" if gap.required_skill_coverage is not None else "N/A"
        cov_note = f"{len(gap.matched_required_skills)} of {gap.total_required_skills} required"
        matched_val = str(len(gap.matched_required_skills))
        missing_val = str(len(gap.missing_required_skills))
    else:
        cov_val, cov_note = "—", "Pending analysis"
        matched_val, missing_val = "—", "Pending analysis"

    _render_kpi_row(
        [
            ("Skill coverage", cov_val, cov_note),
            ("Matched skills", matched_val, "Documented on resume"),
            ("Skills to prepare", missing_val, "Not evidenced in resume"),
            ("Preparation days", f"{st.session_state.prep_days} days", f"{st.session_state.hours_per_day:.1f} hrs/day ({total_hrs:.1f} hrs)"),
        ]
    )

    if gap is None:
        st.html('<div class="ps-section-heading">Get started</div>')
        st.write(
            "Configure your target company, upload your resume, and add the job description "
            "under **Profile & Documents** to compute skill coverage and build a tailored plan."
        )
        c1, c2, _ = st.columns([1.1, 1.1, 2.8])
        if c1.button("Open Profile & Documents", type="primary", width="stretch"):
            go_to_page("Profile & Documents")
        if c2.button("Load sample data", type="secondary", width="stretch"):
            if load_sample_demo_data():
                go_to_page("Profile & Documents")
        return

    # Recommended next action (single clean line with button)
    if roadmap is None:
        next_text, next_page, next_cta = (
            "Generate a day-wise study roadmap prioritized around missing mandatory skills.",
            "Study Roadmap",
            "Open Study Roadmap",
        )
    elif not st.session_state.interview_questions:
        next_text, next_page, next_cta = (
            "Generate role- and project-specific interview questions to start practicing.",
            "Interview Questions",
            "Open Questions",
        )
    elif st.session_state.vector_store is None:
        next_text, next_page, next_cta = (
            "Upload and index study notes to enable document-grounded answers in Study Assistant.",
            "Profile & Documents",
            "Manage Documents",
        )
    else:
        next_text, next_page, next_cta = (
            "Continue revision with your notes in Study Assistant or practice a mock round.",
            "Study Assistant",
            "Open Study Assistant",
        )

    with st.container(border=True):
        nc1, nc2 = st.columns([3.2, 1], vertical_alignment="center")
        nc1.markdown(f"**Recommended next action:** {next_text}")
        if nc2.button(next_cta, type="primary", width="stretch"):
            go_to_page(next_page)

    st.space("small")

    left, right = st.columns([1.3, 1])
    with left:
        st.html('<div class="ps-section-heading">Skill gap overview</div>')
        st.altair_chart(_build_skill_overview_chart(gap))
        st.caption(
            "Reflects documented resume evidence vs. required JD skills. "
            "Not an ATS score or hiring probability."
        )
    with right:
        st.html('<div class="ps-section-heading">Preparation priorities</div>')
        priorities = gap.preparation_priorities or [
            f"Study {s}" for s in gap.missing_required_skills[:4]
        ]
        if priorities:
            rows = "".join(
                f"""
                <div class="ps-list-row">
                    <div class="ps-row-title">{idx}. {_esc(item)}</div>
                    <div class="ps-row-side"><span class="ps-status ps-status-warn">Priority</span></div>
                </div>
                """
                for idx, item in enumerate(priorities[:5], start=1)
            )
            st.html(rows)
        else:
            st.caption("No high-priority skill gaps identified.")

    _render_rule()

    b_left, b_right = st.columns([1.3, 1])
    with b_left:
        st.html('<div class="ps-section-heading">Upcoming study sessions</div>')
        if roadmap is not None and roadmap.sessions:
            upcoming_df = pd.DataFrame(
                [
                    {
                        "Day": f"Day {s.day}",
                        "Topic": s.topic,
                        "Priority": s.priority,
                        "Duration": f"{s.duration_hours:.1f} hrs",
                    }
                    for s in roadmap.sessions[:6]
                ]
            )
            st.dataframe(upcoming_df, hide_index=True)
        else:
            st.caption("No study roadmap generated yet.")
    with b_right:
        st.html('<div class="ps-section-heading">Uploaded study materials</div>')
        if st.session_state.study_sources:
            file_rows = "".join(
                f"""
                <div class="ps-list-row">
                    <div class="ps-row-title">{_esc(name)}</div>
                    <div class="ps-row-side"><span class="ps-status ps-status-ok">Indexed</span></div>
                </div>
                """
                for name in st.session_state.study_sources
            )
            st.html(file_rows)
        else:
            st.caption("No study materials indexed yet.")


# ---------------------------------------------------------------------------
# Page 2: Profile & Documents (Dedicated Upload & Configuration Panel)
# ---------------------------------------------------------------------------


def render_documents_page() -> None:
    _render_page_header(
        "Profile & Documents",
        "Manage target role settings, resume, job description, and study materials used by PrepSync AI.",
    )

    if not is_valid_api_key(get_google_api_key()):
        st.warning(
            "Add `GOOGLE_API_KEY` inside a local `.env` file to run AI analysis, roadmaps, "
            "questions, and Study Assistant. Local note indexing still works without an API key.",
            icon=":material/key:",
        )

    suffix = st.session_state.upload_reset_counter

    # Target role & schedule
    top_l, top_r = st.columns([2.8, 1], vertical_alignment="center")
    top_l.html('<div class="ps-section-heading">Target role & schedule</div>')
    if top_r.button("Load sample data", type="secondary", width="stretch"):
        if load_sample_demo_data():
            st.toast("Sample resume, job description, and study notes loaded.")
            st.rerun()

    c1, c2, c3, c4 = st.columns([1.4, 1.5, 0.7, 0.7])
    st.session_state.company_name = c1.text_input(
        "Company name",
        value=st.session_state.company_name,
        placeholder="e.g., NimbusTech Systems",
    )
    st.session_state.job_role = c2.text_input(
        "Job role",
        value=st.session_state.job_role,
        placeholder="e.g., Backend Software Engineer",
    )
    st.session_state.prep_days = int(
        c3.number_input("Prep days", MIN_PREP_DAYS, MAX_PREP_DAYS, int(st.session_state.prep_days), step=1)
    )
    st.session_state.hours_per_day = float(
        c4.number_input("Hours / day", MIN_HOURS_PER_DAY, MAX_HOURS_PER_DAY, float(st.session_state.hours_per_day), step=0.5)
    )
    st.caption(
        f"Total preparation budget: {st.session_state.prep_days * st.session_state.hours_per_day:.1f} hours. "
        "Leave company or role blank to extract them from the job description."
    )

    _render_rule()

    # Resume & Job Description
    col_res, col_jd = st.columns(2)
    with col_res:
        st.html('<div class="ps-section-heading">Student resume</div>')
        uploaded_resume = st.file_uploader(
            "Upload resume (PDF or TXT, max 20 MB)",
            type=["pdf", "txt"],
            accept_multiple_files=False,
            key=f"setup_resume_{suffix}",
        )
        if uploaded_resume is not None:
            st.session_state.resume_file_obj = _StoredFile(uploaded_resume.name, uploaded_resume.getvalue())
        if st.session_state.resume_file_obj is not None:
            rf = st.session_state.resume_file_obj
            rc_a, rc_b = st.columns([3, 1], vertical_alignment="center")
            rc_a.caption(f"Ready: **{rf.name}** ({_format_bytes(rf.size)}) · Contact details redacted before analysis.")
            if rc_b.button("Remove", type="secondary", width="stretch", key="rm_resume"):
                st.session_state.resume_file_obj = None
                st.session_state.profile_signature = None
                st.rerun()

    with col_jd:
        st.html('<div class="ps-section-heading">Job description</div>')
        jd_mode = st.radio(
            "Input method",
            options=["Paste text", "Upload file"],
            index=0 if st.session_state.jd_input_mode == "Paste text" else 1,
            horizontal=True,
            label_visibility="collapsed",
            key=f"setup_jd_mode_{suffix}",
        )
        st.session_state.jd_input_mode = jd_mode
        if jd_mode == "Upload file":
            uploaded_jd = st.file_uploader(
                "Upload job description (PDF, TXT, or MD)",
                type=["pdf", "txt", "md"],
                accept_multiple_files=False,
                key=f"setup_jd_file_{suffix}",
            )
            if uploaded_jd is not None:
                st.session_state.jd_file_obj = _StoredFile(uploaded_jd.name, uploaded_jd.getvalue())
            if st.session_state.jd_file_obj is not None:
                jf = st.session_state.jd_file_obj
                jc_a, jc_b = st.columns([3, 1], vertical_alignment="center")
                jc_a.caption(f"Ready: **{jf.name}** ({_format_bytes(jf.size)})")
                if jc_b.button("Remove", type="secondary", width="stretch", key="rm_jd"):
                    st.session_state.jd_file_obj = None
                    st.session_state.profile_signature = None
                    st.rerun()
        else:
            st.session_state.jd_pasted_text = st.text_area(
                "Job description text",
                value=st.session_state.jd_pasted_text,
                height=135,
                placeholder="Paste the complete job description here...",
                label_visibility="collapsed",
                key=f"setup_jd_text_{suffix}",
            )

    a_col, _ = st.columns([1.2, 2.8])
    if a_col.button("Analyze profile", type="primary", width="stretch"):
        run_profile_analysis()

    _render_rule()

    # Study materials
    st.html('<div class="ps-section-heading">Study materials (optional for RAG)</div>')
    st.caption(
        "Upload lecture notes, subject guides, or documented interview experiences. "
        "Unchanged files are skipped via SHA-256 hashing; new files are indexed incrementally."
    )
    sc_left, sc_right = st.columns([1.6, 1])
    with sc_left:
        uploaded_notes = st.file_uploader(
            "Upload study materials (PDF, TXT, or MD — multiple allowed)",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key=f"setup_notes_{suffix}",
        )
        if uploaded_notes:
            st.session_state.study_file_objs = [_StoredFile(f.name, f.getvalue()) for f in uploaded_notes]

        if st.session_state.study_file_objs:
            indexed_names = set(st.session_state.study_sources)
            rows = []
            for f in st.session_state.study_file_objs:
                status_text = "Indexed" if f.name in indexed_names else "Ready to index"
                status_cls = "ps-status-ok" if f.name in indexed_names else "ps-status-muted"
                rows.append(
                    f"""
                    <div class="ps-list-row">
                        <div>
                            <div class="ps-row-title">{_esc(f.name)}</div>
                            <div class="ps-row-meta">{_format_bytes(f.size)}</div>
                        </div>
                        <div class="ps-row-side"><span class="ps-status {status_cls}">{_esc(status_text)}</span></div>
                    </div>
                    """
                )
            st.html("".join(rows))

    with sc_right:
        with st.expander("Indexing & retrieval settings", expanded=False):
            st.session_state.chunk_size = st.slider("Chunk size (characters)", MIN_CHUNK_SIZE, MAX_CHUNK_SIZE, int(st.session_state.chunk_size), step=100)
            max_overlap = min(MAX_CHUNK_OVERLAP, st.session_state.chunk_size - 50)
            st.session_state.chunk_overlap = st.slider("Chunk overlap (characters)", MIN_CHUNK_OVERLAP, max_overlap, min(int(st.session_state.chunk_overlap), max_overlap), step=50)
            st.session_state.top_k = st.slider("Retrieved chunks (top-k)", MIN_TOP_K, MAX_TOP_K, int(st.session_state.top_k))
        if st.button("Process study materials", type="primary", width="stretch"):
            process_study_materials()
        if st.session_state.study_file_objs:
            if st.button("Clear study materials", type="secondary", width="stretch"):
                st.session_state.study_file_objs = []
                st.session_state.vector_store = None
                st.session_state.study_chunks = []
                st.session_state.study_sources = []
                st.session_state.study_doc_cache = {}
                st.session_state.study_signature = None
                st.session_state.chat_messages = []
                st.rerun()


# ---------------------------------------------------------------------------
# Page 3: Resume & Job Description Analysis (Analytical Report)
# ---------------------------------------------------------------------------


def render_analysis_page() -> None:
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    _render_page_header(
        "Resume Analysis",
        "Deterministic comparison of documented resume skills against extracted job description requirements.",
    )

    if resume is None or jd is None or gap is None:
        st.write("No profile analysis has been run yet. Upload your resume and job description first.")
        if st.button("Go to Profile & Documents", type="primary"):
            go_to_page("Profile & Documents")
        return

    c_req, c_pref = st.columns(2)
    with c_req:
        st.html('<div class="ps-subtle-heading">Required skill coverage</div>')
        if gap.required_skill_coverage is not None:
            st.progress(
                min(1.0, gap.required_skill_coverage / 100.0),
                text=f"{gap.required_skill_coverage:.1f}% ({len(gap.matched_required_skills)} of {gap.total_required_skills} required skills matched)",
            )
        else:
            st.caption("Unavailable — no mandatory skills detected in the job description.")
    with c_pref:
        st.html('<div class="ps-subtle-heading">Preferred skill coverage</div>')
        if gap.preferred_skill_coverage is not None:
            st.progress(
                min(1.0, gap.preferred_skill_coverage / 100.0),
                text=f"{gap.preferred_skill_coverage:.1f}% ({len(gap.matched_preferred_skills)} of {gap.total_preferred_skills} preferred skills matched)",
            )
        else:
            st.caption("No separate preferred skills identified in the job description.")

    st.caption(
        "Formula: (Matched required skills / Total required skills) × 100. "
        "Missing skills are items not evidenced in your resume, not proof you lack them. "
        "This is not an ATS score or hiring probability."
    )

    _render_rule()

    # Primary Analytical Table
    st.html('<div class="ps-section-heading">Skill gap matrix</div>')
    partial_set = {s.lower() for s in gap.partially_matched_skills}
    table_rows: list[dict[str, str]] = []
    for s in gap.matched_required_skills:
        table_rows.append({"Skill": s, "Requirement": "Required", "Resume Evidence": _find_resume_evidence(s, resume), "Status": "● Matched", "Priority": "Maintain"})
    for s in gap.missing_required_skills:
        is_part = s.lower() in partial_set
        table_rows.append({"Skill": s, "Requirement": "Required", "Resume Evidence": _find_resume_evidence(s, resume), "Status": "◐ Partial (verify)" if is_part else "○ Not evidenced", "Priority": "High"})
    for s in gap.matched_preferred_skills:
        table_rows.append({"Skill": s, "Requirement": "Preferred", "Resume Evidence": _find_resume_evidence(s, resume), "Status": "● Matched", "Priority": "Maintain"})
    for s in gap.missing_preferred_skills:
        table_rows.append({"Skill": s, "Requirement": "Preferred", "Resume Evidence": _find_resume_evidence(s, resume), "Status": "○ Not evidenced", "Priority": "Low"})
    for s in gap.additional_relevant_skills[:12]:
        table_rows.append({"Skill": s, "Requirement": "Additional", "Resume Evidence": _find_resume_evidence(s, resume), "Status": "● Evidenced", "Priority": "Optional"})

    if table_rows:
        df = pd.DataFrame(table_rows)
        filter_choice = st.radio(
            "Filter skills",
            options=["All", "Required", "Preferred", "Additional"],
            horizontal=True,
            label_visibility="collapsed",
        )
        view_df = df if filter_choice == "All" else df[df["Requirement"] == filter_choice]
        st.dataframe(view_df, hide_index=True)

    _render_rule()

    # Recommendations & Strengths
    r1, r2 = st.columns(2)
    with r1:
        st.html('<div class="ps-section-heading">Relevant strengths</div>')
        if gap.strengths:
            for item in gap.strengths:
                st.write(f"- {item}")
        else:
            st.caption("No qualitative strengths returned.")
        if gap.recommended_topics:
            st.html('<div class="ps-section-heading">Recommended topics</div>')
            st.write(", ".join(gap.recommended_topics))
    with r2:
        st.html('<div class="ps-section-heading">Preparation recommendations</div>')
        for idx, item in enumerate(gap.preparation_priorities, start=1):
            st.write(f"{idx}. {item}")
        if gap.actionable_recommendations:
            for item in gap.actionable_recommendations:
                st.write(f"- {item}")

    _render_rule()

    # Two-column Resume & JD Overviews
    ov1, ov2 = st.columns(2)
    with ov1:
        st.html('<div class="ps-section-heading">Resume overview</div>')
        if resume.education:
            st.markdown("**Education**")
            for e in resume.education:
                st.write(f"- {e}")
        if resume.projects:
            st.markdown("**Projects**")
            for p in resume.projects:
                tech = f" ({', '.join(p.technologies)})" if p.technologies else ""
                st.write(f"- **{p.name}**{tech} — {p.description}")
        if resume.internships:
            st.markdown("**Internships**")
            for i in resume.internships:
                st.write(f"- {i}")
        if resume.certifications:
            st.markdown("**Certifications**")
            for c in resume.certifications:
                st.write(f"- {c}")
    with ov2:
        st.html('<div class="ps-section-heading">Job requirements overview</div>')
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
        if jd.soft_skills:
            st.markdown("**Soft skills**")
            st.write(", ".join(jd.soft_skills))

    st.space("small")
    with st.expander("Review and edit extracted skills"):
        st.caption("Updating these lists recomputes exact coverage deterministically in Python.")
        ec1, ec2, ec3 = st.columns(3)
        ed_res = ec1.text_area("Resume skills (comma-separated)", value=", ".join(resume.technical_skills), height=95)
        ed_req = ec2.text_area("Required JD skills", value=", ".join(jd.required_skills), height=95)
        ed_pref = ec3.text_area("Preferred JD skills", value=", ".join(jd.preferred_skills), height=95)
        if st.button("Update and recompute", type="primary"):
            updated_resume = resume.model_copy(update={"technical_skills": _parse_csv_skills(ed_res)})
            updated_jd = jd.model_copy(update={"required_skills": _parse_csv_skills(ed_req), "preferred_skills": _parse_csv_skills(ed_pref)})
            st.session_state.resume_analysis = updated_resume
            st.session_state.jd_analysis = updated_jd
            st.session_state.skill_gap = analyze_skill_gap_deterministic(updated_resume, updated_jd)
            invalidate_dependent_outputs()
            st.rerun()


# ---------------------------------------------------------------------------
# Page 4: Study Roadmap (Structured Planner)
# ---------------------------------------------------------------------------


def render_roadmap_page() -> None:
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap
    days = int(st.session_state.prep_days)
    hours = float(st.session_state.hours_per_day)

    _render_page_header(
        "Study Roadmap",
        "Day-wise preparation schedule prioritized by missing mandatory skills and capped to your available hours.",
    )

    if resume is None or jd is None or gap is None:
        st.write("Analyze your resume and job description first to generate a preparation roadmap.")
        if st.button("Go to Profile & Documents", type="primary"):
            go_to_page("Profile & Documents")
        return

    roadmap = st.session_state.roadmap
    a1, a2, a3, _ = st.columns([1.2, 1.0, 0.9, 2.0])
    btn_label = "Regenerate roadmap" if roadmap else "Generate roadmap"
    if a1.button(btn_label, type="primary", width="stretch"):
        api_key = _require_api_key()
        if api_key:
            with st.spinner("Generating day-wise study roadmap..."):
                try:
                    t_rm = time.perf_counter()
                    new_rm, used_rm_model = call_with_model_fallback(
                        operation=lambda model_llm: generate_preparation_roadmap(
                            resume=resume,
                            jd=jd,
                            skill_gap=gap,
                            available_days=days,
                            hours_per_day=hours,
                            llm=model_llm,
                            study_material_names=st.session_state.study_sources,
                        ),
                        llm_factory=lambda m: get_reusable_llm(max_output_tokens=MAX_TOKENS_ROADMAP, model_name=m),
                    )
                    _ = used_rm_model
                    rm_ms = (time.perf_counter() - t_rm) * 1000.0
                    st.session_state.roadmap = new_rm
                    st.session_state.roadmap_signature = compute_text_signature(days, hours)
                    st.session_state.roadmap_completed = {}
                    record_perf_event(st.session_state.perf_log, "Roadmap gen", rm_ms, llm_calls=1, cache_status="MISS")
                    st.rerun()
                except Exception as exc:
                    st.error(get_friendly_error_message(exc))

    if roadmap is None:
        st.caption(f"Available schedule budget: {days} day(s) × {hours:.1f} hrs/day = {days * hours:.1f} total hours.")
        return

    a2.download_button("Download Markdown", data=roadmap_to_markdown(roadmap), file_name="prepsync_roadmap.md", mime="text/markdown", width="stretch")
    a3.download_button("Download CSV", data=roadmap_to_csv(roadmap), file_name="prepsync_roadmap.csv", mime="text/csv", width="stretch")

    if st.session_state.roadmap_signature != compute_text_signature(days, hours):
        st.warning("Preparation days or daily hours changed. Click **Regenerate roadmap** to update the schedule.")

    st.space("small")
    _render_kpi_row(
        [
            ("Total duration", f"{roadmap.available_days} days", f"{roadmap.hours_per_day:.1f} hrs/day limit"),
            ("Available hours", f"{roadmap.total_available_hours:.1f} hrs", "Maximum capacity"),
            ("Scheduled hours", f"{roadmap.total_scheduled_hours:.1f} hrs", "Budget-enforced"),
            ("Planned topics", str(len(roadmap.sessions)), f"{len(roadmap.deferred_topics)} deferred"),
        ]
    )

    if roadmap.sessions:
        completed_count = sum(1 for idx in range(len(roadmap.sessions)) if st.session_state.roadmap_completed.get(idx, False))
        st.progress(completed_count / len(roadmap.sessions), text=f"Progress: {completed_count} of {len(roadmap.sessions)} sessions completed")

    if roadmap.strategy_summary:
        st.caption(roadmap.strategy_summary)

    st.altair_chart(_build_daily_hours_chart(roadmap))
    _render_rule()

    unique_days = sorted({s.day for s in roadmap.sessions})
    day_filter = (
        st.selectbox("Filter by day", options=["All days"] + [f"Day {d}" for d in unique_days], label_visibility="collapsed")
        if len(unique_days) > 1
        else "All days"
    )

    current_day = None
    for idx, s in enumerate(roadmap.sessions):
        if day_filter != "All days" and f"Day {s.day}" != day_filter:
            continue
        if s.day != current_day:
            current_day = s.day
            st.html(f'<div class="ps-section-heading">Day {s.day}</div>')

        p_cls = "ps-status-warn" if s.priority == "High" else ("ps-status-accent" if s.priority == "Medium" else "ps-status-muted")
        c_chk, c_body = st.columns([0.05, 0.95], vertical_alignment="top")
        checked = c_chk.checkbox(f"Done {idx}", value=bool(st.session_state.roadmap_completed.get(idx, False)), key=f"rm_chk_{idx}", label_visibility="collapsed")
        st.session_state.roadmap_completed[idx] = checked

        subtopics_str = ", ".join(s.subtopics) if s.subtopics else "Core concepts"
        c_body.html(
            f"""
            <div class="ps-list-row" style="padding-top:0.15rem;">
                <div>
                    <div class="ps-row-title" style="{'text-decoration:line-through;color:#64748B;' if checked else ''}">{_esc(s.topic)}</div>
                    <div class="ps-row-meta">{_esc(s.learning_objective)}</div>
                    <div class="ps-row-meta"><strong>Subtopics:</strong> {_esc(subtopics_str)} · <strong>Material:</strong> {_esc(s.study_material_ref)}</div>
                    {f'<div class="ps-row-meta"><strong>Practice:</strong> {_esc(s.practice_activity)}</div>' if s.practice_activity else ''}
                </div>
                <div class="ps-row-side">
                    <div><span class="ps-status {p_cls}">{_esc(s.priority)}</span></div>
                    <div>{s.duration_hours:.1f} hrs</div>
                </div>
            </div>
            """
        )

    if roadmap.deferred_topics:
        _render_rule()
        st.html('<div class="ps-subtle-heading">Deferred topics (outside available budget)</div>')
        st.write(", ".join(roadmap.deferred_topics))


# ---------------------------------------------------------------------------
# Page 5: Interview Questions (Clean Numbered Workspace)
# ---------------------------------------------------------------------------


def render_questions_page() -> None:
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    _render_page_header(
        "Interview Questions",
        "Role- and project-specific practice questions clearly labeled as predicted or documented.",
    )

    if resume is None or jd is None or gap is None:
        st.write("Analyze your resume and job description first to generate tailored interview questions.")
        if st.button("Go to Profile & Documents", type="primary"):
            go_to_page("Profile & Documents")
        return

    c1, c2, c3, c4 = st.columns([2, 1.1, 0.8, 1.1], vertical_alignment="bottom")
    category = c1.selectbox("Category", options=QUESTION_CATEGORIES)
    difficulty = c2.selectbox("Difficulty", options=DIFFICULTY_LEVELS, index=1)
    num_q = c3.number_input("Questions", min_value=2, max_value=15, value=6, step=1)
    gen_clicked = c4.button("Generate questions", type="primary", width="stretch")

    if gen_clicked:
        api_key = _require_api_key()
        if api_key:
            with st.spinner("Generating interview questions..."):
                try:
                    t_q = time.perf_counter()
                    notes_docs = None
                    if st.session_state.vector_store is not None:
                        hint = f"{jd.job_title} {' '.join(jd.required_skills[:5])} interview questions"
                        notes_docs = retrieve_relevant_chunks(st.session_state.vector_store, hint, top_k=3)
                    (questions, llm_calls), _ = call_with_model_fallback(
                        operation=lambda model_llm: generate_interview_questions(
                            category=category,
                            difficulty=difficulty,
                            num_questions=int(num_q),
                            resume=resume,
                            jd=jd,
                            skill_gap=gap,
                            llm=model_llm,
                            notes_docs=notes_docs,
                        ),
                        llm_factory=lambda m: get_reusable_llm(max_output_tokens=MAX_TOKENS_QUESTIONS, model_name=m),
                    )
                    q_ms = (time.perf_counter() - t_q) * 1000.0
                    st.session_state.interview_questions = questions
                    st.session_state.questions_meta = (category, difficulty)
                    record_perf_event(st.session_state.perf_log, f"Questions ({len(questions)})", q_ms, llm_calls=llm_calls, cache_status="MISS")
                except Exception as exc:
                    st.error(get_friendly_error_message(exc))

    questions = st.session_state.interview_questions
    if not questions:
        st.caption("Select a category, difficulty, and count, then click **Generate questions**.")
        return

    _render_rule()

    t1, t2, t3 = st.columns([2, 1, 1], vertical_alignment="center")
    unique_cats = sorted({q.category for q in questions})
    cat_filter = t1.selectbox("Filter displayed questions", options=["All categories"] + unique_cats, label_visibility="collapsed")
    expand_all = t2.checkbox("Expand all answers", value=False)
    t3.download_button(
        "Download Markdown",
        data=questions_to_markdown(questions, jd.company_name, jd.job_title),
        file_name="prepsync_interview_questions.md",
        mime="text/markdown",
        width="stretch",
    )

    visible_qs = [q for q in questions if cat_filter == "All categories" or q.category == cat_filter]
    for idx, q in enumerate(visible_qs, start=1):
        ev_label = "Documented" if q.evidence_type == "Documented Previous Question" else "Predicted"
        st.html(
            f"""
            <div class="ps-q-header">
                <div class="ps-q-meta">{_esc(q.category)} · {_esc(q.difficulty)} · {_esc(q.topic)} · {_esc(ev_label)}</div>
                <div class="ps-q-text">{idx}. {_esc(q.question)}</div>
            </div>
            """
        )
        if q.relevance:
            st.caption(f"Relevance: {q.relevance}")
        with st.expander("View suggested answer", expanded=expand_all):
            st.markdown(q.suggested_answer)
            if q.key_points:
                st.markdown("**Key points**")
                for pt in q.key_points:
                    st.write(f"- {pt}")


# ---------------------------------------------------------------------------
# Page 6: AI Study Assistant (Distraction-Free Reading Interface)
# ---------------------------------------------------------------------------


def _render_study_sources(sources: list[dict[str, Any]], cited_ids: list[int]) -> None:
    if not sources:
        return
    cited_set = set(cited_ids)
    with st.expander(f"Document references ({len(sources)} retrieved, {len(cited_set)} cited)"):
        st.caption("Identifiers come directly from retrieved FAISS chunk metadata.")
        for ref in sources:
            sid = ref["source_id"]
            status_lbl = "Cited" if sid in cited_set else "Retrieved"
            page_part = f", p. {ref['page']}" if ref.get("page") is not None else ""
            st.html(
                f"""
                <div class="ps-source-item">
                    <div class="ps-row-title">Source {sid} — {_esc(ref['source_name'])}{_esc(page_part)}</div>
                    <div class="ps-row-meta">{_esc(status_lbl)} · Chunk {_esc(ref['chunk_id'])}</div>
                </div>
                """
            )
            st.caption(ref["content"])


def _render_chat_entry(msg: dict[str, Any], is_latest: bool, msg_idx: int) -> None:
    st.markdown(msg["content"])

    if msg.get("general_knowledge_note"):
        with st.container(border=True):
            st.caption("**General knowledge supplement (not from uploaded study materials)**")
            st.markdown(msg["general_knowledge_note"])

    meta_parts: list[str] = []
    if msg.get("response_time") is not None:
        meta_parts.append(f"{msg['response_time']:.2f}s")
    if msg.get("ttft_ms") is not None:
        meta_parts.append(f"TTFT {msg['ttft_ms']:.0f} ms")
    if msg.get("retrieved_count") is not None:
        meta_parts.append(f"{msg['retrieved_count']} chunk(s)")
    if msg.get("explanation_mode"):
        meta_parts.append(msg["explanation_mode"])
    if meta_parts:
        st.caption(" · ".join(meta_parts))

    if msg.get("standalone_query") and msg.get("question") and msg["standalone_query"].lower() != msg["question"].lower():
        st.caption(f"Search query: {msg['standalone_query']}")

    _render_study_sources(msg.get("sources", []), msg.get("cited_source_ids", []))

    if is_latest and msg.get("question"):
        st.download_button(
            "Download answer",
            data=build_answer_markdown_export(
                question=msg["question"],
                answer=msg["content"],
                sources=msg.get("sources", []),
                cited_ids=msg.get("cited_source_ids", []),
                general_note=msg.get("general_knowledge_note", ""),
                response_time=msg.get("response_time"),
            ),
            file_name="prepsync_study_answer.md",
            mime="text/markdown",
            key=f"dl_study_{msg_idx}",
        )


def render_study_assistant_page() -> None:
    kb_ready = st.session_state.vector_store is not None
    top_k = int(st.session_state.top_k)

    _render_page_header(
        "Study Assistant",
        "Ask questions grounded in your uploaded study materials with verifiable document references.",
    )

    c_mode, c_opt, c_clear = st.columns([1.8, 1.8, 0.8], vertical_alignment="bottom")
    explanation_mode = c_mode.selectbox("Explanation mode", options=EXPLANATION_MODES, index=0)
    allow_general = c_opt.checkbox("Include general knowledge when notes lack info", value=False)
    if c_clear.button("Clear chat", type="secondary", width="stretch", disabled=not st.session_state.chat_messages):
        st.session_state.chat_messages = []
        st.session_state.pending_study_prompt = None
        st.rerun()

    st.caption(
        f"Indexed knowledge base: {len(st.session_state.study_sources)} file(s), "
        f"{len(st.session_state.study_chunks)} chunks · Retrieving top {top_k}."
    )
    _render_rule()

    if not kb_ready and not allow_general:
        st.write("Upload and process study materials under **Profile & Documents**, or enable the general-knowledge option above.")
        if st.button("Open Profile & Documents", type="primary"):
            go_to_page("Profile & Documents")
        return

    if not st.session_state.chat_messages:
        st.html('<div class="ps-subtle-heading">Example questions</div>')
        for idx, sq in enumerate(SUGGESTED_STUDY_QUESTIONS):
            if st.button(sq, type="secondary", key=f"starter_q_{idx}"):
                st.session_state.pending_study_prompt = sq
                st.rerun()

    total_msgs = len(st.session_state.chat_messages)
    for idx, msg in enumerate(st.session_state.chat_messages):
        with st.chat_message(msg["role"]):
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
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            api_key = _require_api_key()
            if not api_key:
                return
            try:
                llm = get_reusable_llm(max_output_tokens=MAX_TOKENS_RAG, streaming=True)
                resume = st.session_state.resume_analysis
                jd = st.session_state.jd_analysis
                company = (jd.company_name if jd else "") or st.session_state.company_name
                role = (jd.job_title if jd else "") or st.session_state.job_role
                profile_summary = summarize_profile_for_prompt(resume, query=prompt) if resume else ""
                jd_summary = summarize_jd_for_prompt(jd, query=prompt) if jd else ""

                with st.spinner("Retrieving relevant notes..."):
                    token_gen, meta = stream_study_answer(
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

                streamed_text = st.write_stream(token_gen)
                final_answer = str(streamed_text or "").strip() or meta["answer"]

                record_perf_event(
                    st.session_state.perf_log,
                    "RAG chat (stream)",
                    meta["response_time"] * 1000.0,
                    llm_calls=meta["llm_calls"],
                    cache_status="MISS",
                    ttft_ms=meta["ttft_ms"],
                )

                assistant_msg = {
                    "role": "assistant",
                    "content": final_answer,
                    "general_knowledge_note": meta["general_knowledge_note"],
                    "question": prompt,
                    "sources": meta["sources"],
                    "cited_source_ids": meta["cited_source_ids"],
                    "retrieved_count": meta["retrieved_count"],
                    "response_time": meta["response_time"],
                    "ttft_ms": meta["ttft_ms"],
                    "standalone_query": meta["standalone_query"],
                    "explanation_mode": meta["explanation_mode"],
                }
                st.session_state.chat_messages.append(assistant_msg)
                if meta.get("general_knowledge_note"):
                    with st.container(border=True):
                        st.caption("**General knowledge supplement (not from uploaded study materials)**")
                        st.markdown(meta["general_knowledge_note"])
                cap_parts = [f"{meta['response_time']:.2f}s"]
                if meta.get("ttft_ms") is not None:
                    cap_parts.append(f"TTFT {meta['ttft_ms']:.0f} ms")
                cap_parts.append(f"{meta['retrieved_count']} chunk(s)")
                cap_parts.append(f"{meta['llm_calls']} LLM call(s)")
                st.caption(" · ".join(cap_parts))
                _render_study_sources(meta["sources"], meta["cited_source_ids"])
                st.download_button(
                    "Download answer",
                    data=build_answer_markdown_export(
                        question=prompt,
                        answer=final_answer,
                        sources=meta["sources"],
                        cited_ids=meta["cited_source_ids"],
                        general_note=meta["general_knowledge_note"],
                        response_time=meta["response_time"],
                    ),
                    file_name="prepsync_study_answer.md",
                    mime="text/markdown",
                    key=f"dl_study_{len(st.session_state.chat_messages) - 1}",
                )
            except Exception as exc:
                err_text = get_friendly_error_message(exc)
                st.error(err_text)
                st.session_state.chat_messages.append({"role": "assistant", "content": err_text})


# ---------------------------------------------------------------------------
# Page 7: Mock Interview (Minimal Practice Workspace)
# ---------------------------------------------------------------------------


def render_mock_interview_page() -> None:
    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    _render_page_header(
        "Mock Interview",
        "Optional written practice rounds with structured feedback. Practice scores are estimates only, not hiring evaluations.",
    )

    if resume is None or jd is None or gap is None:
        st.write("Analyze your resume and job description first to start a mock interview.")
        if st.button("Go to Profile & Documents", type="primary"):
            go_to_page("Profile & Documents")
        return

    if st.session_state.mock_history:
        scores = [item["feedback"].practice_score for item in st.session_state.mock_history]
        avg_score = sum(scores) / len(scores)
        _render_kpi_row(
            [
                ("Questions answered", str(len(scores)), "Completed rounds"),
                ("Average score", f"{avg_score:.1f} / 10", "Practice assessment"),
                ("Latest score", f"{scores[-1]} / 10", "Most recent answer"),
                ("Interview type", st.session_state.mock_current_type, "Active session"),
            ]
        )

    c_type, c_btn, _ = st.columns([1.8, 1, 2], vertical_alignment="bottom")
    interview_type = c_type.selectbox("Interview type", options=MOCK_INTERVIEW_TYPES)
    start_label = "Next question" if st.session_state.mock_current_q else "Start session"
    if c_btn.button(start_label, type="primary", width="stretch"):
        api_key = _require_api_key()
        if api_key:
            with st.spinner("Generating question..."):
                try:
                    t_mq = time.perf_counter()
                    asked = [item["question"] for item in st.session_state.mock_history]
                    if st.session_state.mock_current_q:
                        asked.append(st.session_state.mock_current_q.question)
                    q, _ = call_with_model_fallback(
                        operation=lambda model_llm: generate_mock_question(
                            interview_type=interview_type,
                            resume=resume,
                            jd=jd,
                            skill_gap=gap,
                            asked_questions=asked,
                            llm=model_llm,
                        ),
                        llm_factory=lambda m: get_reusable_llm(max_output_tokens=MAX_TOKENS_MOCK, model_name=m),
                    )
                    record_perf_event(st.session_state.perf_log, "Mock question", (time.perf_counter() - t_mq) * 1000.0, llm_calls=1, cache_status="MISS")
                    st.session_state.mock_current_q = q
                    st.session_state.mock_current_type = interview_type
                    st.session_state.mock_last_feedback = None
                except Exception as exc:
                    st.error(get_friendly_error_message(exc))

    current_q = st.session_state.mock_current_q
    if current_q is not None:
        _render_rule()
        st.html(
            f"""
            <div class="ps-q-meta">{_esc(current_q.category)} · {_esc(current_q.topic)}</div>
            <div class="ps-q-text" style="font-size:17px;">{_esc(current_q.question)}</div>
            """
        )
        if current_q.hint:
            with st.expander("Show hint"):
                st.caption(current_q.hint)

        with st.form("mock_answer_form", clear_on_submit=False):
            student_answer = st.text_area(
                "Your answer",
                height=140,
                placeholder="Write your interview response here...",
            )
            submitted = st.form_submit_button("Submit answer", type="primary")

        if submitted:
            api_key = _require_api_key()
            if api_key:
                with st.spinner("Evaluating answer..."):
                    try:
                        t_ev = time.perf_counter()
                        feedback, _ = call_with_model_fallback(
                            operation=lambda model_llm: evaluate_mock_answer(
                                interview_type=st.session_state.mock_current_type,
                                question=current_q.question,
                                student_answer=student_answer,
                                jd=jd,
                                llm=model_llm,
                            ),
                            llm_factory=lambda m: get_reusable_llm(max_output_tokens=MAX_TOKENS_MOCK, model_name=m),
                        )
                        record_perf_event(st.session_state.perf_log, "Mock evaluation", (time.perf_counter() - t_ev) * 1000.0, llm_calls=1, cache_status="MISS")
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
        _render_rule()
        st.html(f'<div class="ps-section-heading">Practice feedback — {fb.practice_score} / 10</div>')
        st.progress(fb.practice_score / 10.0)
        f1, f2, f3 = st.columns(3)
        f1.markdown(f"**Technical correctness**\n\n{fb.technical_correctness}")
        f2.markdown(f"**Completeness**\n\n{fb.completeness}")
        f3.markdown(f"**Clarity**\n\n{fb.clarity}")
        if fb.missing_points:
            st.markdown("**Missing points**")
            for pt in fb.missing_points:
                st.write(f"- {pt}")
        if fb.improvement_suggestions:
            st.markdown("**Suggestions**")
            for s in fb.improvement_suggestions:
                st.write(f"- {s}")
        if fb.improved_answer:
            with st.expander("Improved answer"):
                st.markdown(fb.improved_answer)

    if st.session_state.mock_history:
        _render_rule()
        st.html('<div class="ps-section-heading">Practice history</div>')
        history_df = pd.DataFrame(
            [
                {
                    "Round": idx,
                    "Category": item["category"],
                    "Question": item["question"],
                    "Practice score": f"{item['feedback'].practice_score} / 10",
                }
                for idx, item in enumerate(st.session_state.mock_history, start=1)
            ]
        )
        st.dataframe(history_df, hide_index=True)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    init_session_state()
    st.html(_LIGHT_CSS)
    page = render_sidebar()

    router = {
        "Overview": render_overview_page,
        "Profile & Documents": render_documents_page,
        "Resume Analysis": render_analysis_page,
        "Study Roadmap": render_roadmap_page,
        "Interview Questions": render_questions_page,
        "Study Assistant": render_study_assistant_page,
        "Mock Interview": render_mock_interview_page,
    }
    router[page]()


if __name__ == "__main__":
    main()
