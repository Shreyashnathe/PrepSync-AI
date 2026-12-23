"""PrepSync AI — Personalized Placement Preparation Assistant.

Run locally with:
    python -m streamlit run app.py
"""

from __future__ import annotations

import html
import time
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
    DEVELOPER_MODE,
    DIFFICULTY_LEVELS,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
    INSUFFICIENT_INFO_MESSAGE,
    MAX_HOURS_PER_DAY,
    MAX_PREP_DAYS,
    MAX_TOKENS_MOCK,
    MAX_TOKENS_PROFILE,
    MAX_TOKENS_QUESTIONS,
    MAX_TOKENS_RAG,
    MAX_TOKENS_ROADMAP,
    MIN_HOURS_PER_DAY,
    MIN_PREP_DAYS,
    PRIVACY_NOTICE,
    PROJECT_ROOT,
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
from src.skill_analyzer import (
    analyze_skill_gap_deterministic,
    enrich_skill_gap_with_recommendations,
    normalize_skill,
)
from src.text_splitter import split_documents
from src.utils import (
    build_answer_markdown_export,
    compute_files_signature,
    compute_text_signature,
    is_valid_api_key,
    questions_to_markdown,
    record_perf_event,
    roadmap_to_csv,
    roadmap_to_markdown,
    sha256_bytes,
)
from src.vector_store import add_chunks_to_vector_store, create_vector_store, retrieve_relevant_chunks

# ---------------------------------------------------------------------------
# Page Setup & Centralized Student-Friendly Vocabulary
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=f"{APP_NAME} — Placement Preparation",
    page_icon=":material/menu_book:",
    layout="wide",
    initial_sidebar_state="expanded",
)

SETUP_STEPS: list[str] = [
    "Target Role",
    "Your Resume",
    "Job Description",
    "Preparation Time",
    "Review",
]

# Maps plain student labels -> backend keys (preserves existing src/ contracts).
QUESTION_CATEGORY_OPTIONS: list[tuple[str, str]] = [
    ("Mixed practice", "All Categories (Balanced)"),
    ("Technical questions", "Job Description Technical"),
    ("Questions about your resume", "Resume-Based"),
    ("Questions about your projects", "Project-Based"),
    ("Topics you need to improve", "Skill Gap-Based"),
    ("Situational questions", "Scenario-Based Technical"),
    ("HR questions", "HR & Behavioral"),
    ("Internship and experience", "Internship & Experience"),
]
CATEGORY_LABEL_TO_BACKEND = dict(QUESTION_CATEGORY_OPTIONS)
CATEGORY_BACKEND_TO_LABEL = {backend: label for label, backend in QUESTION_CATEGORY_OPTIONS}

EXPLANATION_MODE_OPTIONS: list[tuple[str, str]] = [
    ("Simple explanation", "Beginner-friendly explanation"),
    ("Interview-ready answer", "Interview-ready answer"),
    ("Detailed explanation", "Detailed technical explanation"),
]
MODE_LABEL_TO_BACKEND = dict(EXPLANATION_MODE_OPTIONS)
MODE_BACKEND_TO_LABEL = {backend: label for label, backend in EXPLANATION_MODE_OPTIONS}

MOCK_TYPE_OPTIONS: list[tuple[str, str]] = [
    ("Mixed interview", "Mixed interview"),
    ("Technical questions", "Technical interview"),
    ("Questions about your resume", "Resume-based interview"),
    ("Questions about your projects", "Project-based interview"),
    ("HR questions", "HR interview"),
]
MOCK_LABEL_TO_BACKEND = dict(MOCK_TYPE_OPTIONS)

STUDENT_STARTER_QUESTIONS: list[str] = [
    "Explain an important topic from my notes in simple words.",
    "Help me revise database concepts for my interview.",
    "Give me an interview-ready answer for a key concept in my notes.",
    "Give me a practical example I can share during the interview.",
    "Help me understand the trickiest concept in my study materials.",
]

PREP_DAY_PRESETS: dict[str, int | None] = {
    "1 day": 1,
    "3 days": 3,
    "7 days": 7,
    "14 days": 14,
    "Custom": None,
}

# Checklist items (manually tracked by the student so learning isn't falsely auto-completed).
CHECKLIST_ITEMS: list[tuple[str, str]] = [
    ("profile", "Set up your preparation profile"),
    ("skills", "Review your strengths and focus areas"),
    ("plan", "Create your study plan"),
    ("questions", "Practice interview questions"),
    ("revise", "Study and revise important topics"),
    ("mock", "Complete a mock interview"),
]

NAV_GETTING_STARTED = [
    ("Welcome", ":material/home:"),
    ("Setup", ":material/checklist:"),
]
NAV_PREPARATION = [
    ("Overview", ":material/space_dashboard:"),
    ("My Skills", ":material/fact_check:"),
    ("Study Plan", ":material/calendar_today:"),
    ("Practice Questions", ":material/quiz:"),
    ("Study Assistant", ":material/forum:"),
    ("Mock Interview", ":material/assignment:"),
]
NAV_MANAGEMENT = [
    ("My Documents", ":material/folder_open:"),
    ("Preparation Settings", ":material/settings:"),
]
ALL_NAV_LABELS = [lbl for lbl, _ in (NAV_GETTING_STARTED + NAV_PREPARATION + NAV_MANAGEMENT)]


# ---------------------------------------------------------------------------
# Lightweight Session File Holder (preserves uploads across navigation)
# ---------------------------------------------------------------------------


class _StoredFile:
    """Stores uploaded bytes in session state so switching steps never clears files."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


# ---------------------------------------------------------------------------
# Student-Friendly Error Messages (zero exposed internals or false causes)
# ---------------------------------------------------------------------------


def get_student_error_message(error: Exception) -> str:
    """Translate technical exceptions into accurate, calm student-facing messages."""
    raw = str(error)
    lower = raw.lower()

    if "api_key_invalid" in lower or "api key not valid" in lower or "invalid api key" in lower or ("missing" in lower and "api key" in lower):
        return (
            "This service isn't set up properly right now. Please contact the administrator "
            "or verify the application configuration."
        )
    if "quota" in lower or "resource_exhausted" in lower or "429" in lower or "rate limit" in lower:
        return "The service is temporarily busy. Please wait a moment and try again."
    if "unavailable" in lower or "503" in lower or "high demand" in lower or "overloaded" in lower:
        return "The service is temporarily busy right now. Your uploaded information is still saved — please try again in a few moments."
    if "deadline_exceeded" in lower or "504" in lower or "timeout" in lower or "timed out" in lower:
        return "That took longer than expected. Your information is still saved — please try again."
    if "connection" in lower or "dns" in lower or "network" in lower or "failed to establish" in lower:
        return "We couldn't connect right now. Please check your internet connection and try again."
    if "permission_denied" in lower or "403" in lower:
        return "We don't have permission to complete this request right now. Please try again later."
    if "validation" in lower or "structured" in lower or "json" in lower:
        return "We couldn't complete the review right now. Your files are still saved — please try again."
    if "unsupported file" in lower or "no extractable text" in lower or "scanned" in lower or "empty" in lower or "decode" in lower:
        return "We couldn't read this document. Please upload a text-based PDF, TXT, or Markdown file."
    if "exceeds" in lower and "limit" in lower:
        return "This file is too large to upload. Please choose a smaller file (under 20 MB)."
    if isinstance(error, ValueError):
        # Preserve safe validation guidance without leaking keys or internal names.
        if any(bad in lower for bad in ("google_api_key", "gemini", "faiss", "langchain", "vector", "embedding")):
            return "Something went wrong. Please check your information and try again."
        return raw

    return "Something went wrong. Your uploaded information is still available — please try again."


# ---------------------------------------------------------------------------
# Clean Light-Theme Design System (Minimal CSS, #2563EB Accent)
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
    background-color: rgba(255, 255, 255, 0.94);
    height: 3rem;
}

footer { visibility: hidden; }

.block-container,
div[data-testid="stMainBlockContainer"] {
    padding-top: 4.5rem;
    padding-right: clamp(1.5rem, 3.5vw, 2.5rem);
    padding-left: clamp(1.5rem, 3.5vw, 2.5rem);
    padding-bottom: 3.5rem;
    max-width: 1120px;
    margin-left: auto;
    margin-right: auto;
}
@media (max-width: 768px) {
    .block-container,
    div[data-testid="stMainBlockContainer"] {
        padding-top: 4rem;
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
    padding: 0.75rem clamp(1.5rem, 3.5vw, 2.5rem) 1rem clamp(1.5rem, 3.5vw, 2.5rem);
    max-width: 880px;
    margin-left: auto;
    margin-right: auto;
}

/* White left sidebar, collapse-safe */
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

.ps-brand {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.2rem 0.45rem 0.85rem 0.45rem;
    border-bottom: 1px solid var(--ps-border);
    margin-bottom: 0.65rem;
}
.ps-brand-mark {
    width: 28px;
    height: 28px;
    border-radius: 6px;
    background-color: var(--ps-accent);
    color: #FFFFFF;
    font-size: 0.8rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.ps-brand-name {
    font-size: 19px;
    font-weight: 600;
    color: var(--ps-text);
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.ps-nav-group {
    font-size: 12px;
    font-weight: 500;
    color: var(--ps-text-muted);
    padding: 0.65rem 0.55rem 0.25rem 0.55rem;
}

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
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background-color: #DBEAFE;
    color: var(--ps-accent-hover);
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background-color: var(--ps-surface);
    color: var(--ps-text-secondary);
    border: 1px solid var(--ps-border);
    justify-content: center;
    font-size: 13px;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background-color: var(--ps-bg);
    color: var(--ps-text);
}

/* Page header */
.ps-page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1.25rem;
    padding-top: 0.25rem;
    padding-bottom: 1.1rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid var(--ps-border);
    flex-wrap: wrap;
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
    margin: 0.3rem 0 0 0;
    line-height: 1.5;
    max-width: 700px;
}
.ps-header-meta {
    text-align: right;
    font-size: 13px;
    color: var(--ps-text-secondary);
    line-height: 1.45;
}
.ps-header-meta strong { color: var(--ps-text); font-weight: 500; }

/* Welcome page typography */
.ps-welcome-wrap {
    max-width: 760px;
    padding-top: 0.5rem;
}
.ps-welcome-title {
    font-size: 32px;
    font-weight: 600;
    color: var(--ps-text);
    line-height: 1.2;
    letter-spacing: -0.02em;
    margin: 0 0 0.75rem 0;
}
.ps-welcome-lead {
    font-size: 15.5px;
    color: var(--ps-text-secondary);
    line-height: 1.6;
    margin: 0 0 1.75rem 0;
}
.ps-step-list {
    border-top: 1px solid var(--ps-border);
    margin: 0.5rem 0 1.5rem 0;
}
.ps-step-row {
    display: flex;
    gap: 1rem;
    padding: 0.9rem 0;
    border-bottom: 1px solid var(--ps-border);
    align-items: flex-start;
}
.ps-step-index {
    width: 26px;
    height: 26px;
    border-radius: 6px;
    background-color: var(--ps-accent-soft);
    color: var(--ps-accent);
    font-size: 13px;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 0.1rem;
}
.ps-step-title {
    font-size: 14.5px;
    font-weight: 600;
    color: var(--ps-text);
    margin: 0 0 0.15rem 0;
}
.ps-step-body {
    font-size: 13.5px;
    color: var(--ps-text-secondary);
    margin: 0;
    line-height: 1.45;
}

/* Wizard progress stepper */
.ps-wizard-steps {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.4rem 0.65rem;
    padding: 0.75rem 1rem;
    background-color: var(--ps-bg);
    border: 1px solid var(--ps-border);
    border-radius: 8px;
    margin-bottom: 1.5rem;
    font-size: 13px;
}
.ps-wiz-item {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    color: var(--ps-text-muted);
    font-weight: 500;
}
.ps-wiz-current { color: var(--ps-accent); font-weight: 600; }
.ps-wiz-done { color: var(--ps-success); }
.ps-wiz-sep { color: #CBD5E1; }

/* Section headings & dividers */
.ps-section-heading {
    font-size: 18px;
    font-weight: 600;
    color: var(--ps-text);
    margin: 0.25rem 0 0.65rem 0;
    line-height: 1.3;
}
.ps-subtle-heading {
    font-size: 14px;
    font-weight: 600;
    color: var(--ps-text);
    margin: 0 0 0.4rem 0;
}
.ps-rule {
    height: 1px;
    background-color: var(--ps-border);
    margin: 1.4rem 0;
}

/* Clean neutral metric row */
.ps-kpi-row {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
}
@media (max-width: 760px) {
    .ps-kpi-row { grid-template-columns: 1fr; }
}
.ps-kpi-box {
    background-color: var(--ps-surface);
    border: 1px solid var(--ps-border);
    border-radius: 8px;
    padding: 0.95rem 1.05rem;
}
.ps-kpi-label {
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ps-text-muted);
    margin-bottom: 0.25rem;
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

/* List rows */
.ps-list-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    padding: 0.72rem 0;
    border-bottom: 1px solid var(--ps-border);
}
.ps-list-row:last-child { border-bottom: none; }
.ps-row-title { font-size: 14px; font-weight: 500; color: var(--ps-text); line-height: 1.4; }
.ps-row-meta { font-size: 13px; color: var(--ps-text-muted); margin-top: 0.15rem; line-height: 1.4; }
.ps-row-side { font-size: 12.5px; color: var(--ps-text-secondary); white-space: nowrap; text-align: right; flex-shrink: 0; }

.ps-status-ok { color: var(--ps-success); font-weight: 500; }
.ps-status-warn { color: var(--ps-warning); font-weight: 500; }
.ps-status-err { color: var(--ps-error); font-weight: 500; }
.ps-status-muted { color: var(--ps-text-muted); font-weight: 500; }
.ps-status-accent { color: var(--ps-accent); font-weight: 500; }

/* Question row */
.ps-q-header {
    padding-top: 0.9rem;
    border-top: 1px solid var(--ps-border);
    margin-top: 0.25rem;
}
.ps-q-meta { font-size: 12.5px; color: var(--ps-text-muted); margin-bottom: 0.25rem; }
.ps-q-text { font-size: 15px; font-weight: 500; color: var(--ps-text); line-height: 1.45; margin-bottom: 0.25rem; }

/* Buttons & form controls */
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

div[data-testid="stFileUploaderDropzone"] {
    background-color: var(--ps-bg);
    border: 1px dashed #CBD5E1;
    border-radius: 8px;
    padding: 0.9rem 1rem;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid var(--ps-border);
    border-radius: 8px;
    background-color: var(--ps-surface);
    box-shadow: none;
}
div[data-testid="stProgress"] > div > div > div > div {
    background-color: var(--ps-accent);
}

/* Chat area */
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
    padding: 0.6rem 0;
}
.ps-source-item:first-child { border-top: none; }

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


def _format_duration_minutes(hours: float) -> str:
    mins = round(hours * 60)
    if mins < 60:
        return f"{mins} minutes"
    whole_h, rem_m = divmod(mins, 60)
    if rem_m == 0:
        return f"{whole_h} hour" if whole_h == 1 else f"{whole_h} hours"
    return f"{whole_h}h {rem_m}m"


def _is_dev_mode() -> bool:
    """Developer diagnostics are strictly hidden unless explicitly enabled."""
    if DEVELOPER_MODE:
        return True
    try:
        return st.query_params.get("debug", "") == "1"
    except Exception:
        return False


def _render_rule() -> None:
    st.html('<div class="ps-rule"></div>')


def _render_page_header(title: str, description: str, show_meta: bool = True) -> None:
    meta_html = ""
    if show_meta:
        jd = st.session_state.jd_analysis
        company = (jd.company_name if jd and jd.company_name else "") or st.session_state.company_name
        role = (jd.job_title if jd and jd.job_title else "") or st.session_state.job_role
        if company or role:
            role_line = " · ".join(x for x in (company, role) if x)
            days = st.session_state.prep_days
            hrs = st.session_state.hours_per_day
            meta_html = (
                f'<div class="ps-header-meta">'
                f'<div><strong>{_esc(role_line)}</strong></div>'
                f'<div>{days} day(s) · {hrs:.1f} hrs/day</div>'
                f'</div>'
            )
    st.html(
        f"""
        <div class="ps-page-header">
            <div>
                <h1 class="ps-page-title">{_esc(title)}</h1>
                <p class="ps-page-desc">{_esc(description)}</p>
            </div>
            {meta_html}
        </div>
        """
    )


def _render_kpi_row(items: list[tuple[str, str, str]]) -> None:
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


def _find_resume_evidence(skill: str, resume: Any) -> str:
    if resume is None:
        return "Not mentioned in your resume"
    target = normalize_skill(skill)
    hits: list[str] = []
    if any(normalize_skill(s) == target for s in resume.technical_skills):
        hits.append("Listed in skills")
    for p in resume.projects:
        if any(normalize_skill(t) == target for t in p.technologies):
            hits.append(f"Used in {p.name}")
    return "; ".join(hits[:2]) if hits else "Not mentioned in your resume"


# ---------------------------------------------------------------------------
# Cached Resources & Session State (All Existing Optimizations Preserved)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Preparing your study materials...")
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
        "active_page": "Welcome",
        "pending_page": None,
        "setup_step": 0,
        "company_name": "",
        "job_role": "",
        "prep_days": DEFAULT_PREP_DAYS,
        "prep_preset": "7 days",
        "hours_per_day": DEFAULT_HOURS_PER_DAY,
        "resume_file_obj": None,
        "jd_file_obj": None,
        "jd_pasted_text": "",
        "jd_input_mode": "Paste the job description",
        "study_file_objs": [],
        "study_file_errors": {},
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
        "checklist_completed": {},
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
        "study_input_prefill": "",
        "mock_history": [],
        "mock_current_q": None,
        "mock_current_type": "Mixed interview",
        "mock_last_feedback": None,
        "upload_reset_counter": 0,
        "confirm_new_prep": False,
        "last_profile_error": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def go_to_page(page_label: str) -> None:
    if page_label in ALL_NAV_LABELS:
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


def start_new_preparation() -> None:
    """Clear the active preparation session cleanly while keeping widget keys safe."""
    next_counter = st.session_state.get("upload_reset_counter", 0) + 1
    for key in list(st.session_state.keys()):
        if key != "upload_reset_counter":
            del st.session_state[key]
    st.session_state.upload_reset_counter = next_counter
    init_session_state()
    st.session_state.pending_page = "Setup"


def load_sample_demo_data() -> bool:
    sample_dir = PROJECT_ROOT / "sample_data"
    resume_path = sample_dir / "sample_resume.txt"
    jd_path = sample_dir / "sample_job_description.txt"
    notes_path = sample_dir / "sample_study_notes.md"
    if not (resume_path.exists() and jd_path.exists() and notes_path.exists()):
        st.error("Sample documents are currently unavailable.")
        return False

    st.session_state.company_name = "NimbusTech Systems"
    st.session_state.job_role = "Junior Backend Software Engineer"
    st.session_state.prep_days = 7
    st.session_state.prep_preset = "7 days"
    st.session_state.hours_per_day = 2.5
    st.session_state.resume_file_obj = _StoredFile(resume_path.name, resume_path.read_bytes())
    st.session_state.jd_file_obj = None
    st.session_state.jd_input_mode = "Paste the job description"
    st.session_state.jd_pasted_text = jd_path.read_text(encoding="utf-8")
    st.session_state.study_file_objs = [_StoredFile(notes_path.name, notes_path.read_bytes())]
    st.session_state.study_file_errors = {}
    st.session_state.setup_step = 4  # Jump directly to Review so the student sees everything ready.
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


def _has_service_key() -> bool:
    return is_valid_api_key(get_google_api_key())


def _has_profile() -> bool:
    return st.session_state.resume_analysis is not None and st.session_state.jd_analysis is not None


def _has_study_materials() -> bool:
    return st.session_state.vector_store is not None and bool(st.session_state.study_sources)


# ---------------------------------------------------------------------------
# Backend Actions (Plain-Language Status, Preserving All Speed Optimizations)
# ---------------------------------------------------------------------------


def run_profile_review(redirect_on_success: bool = False) -> bool:
    """Review resume & JD concurrently, preserve caching & fallback, show plain progress."""
    st.session_state.last_profile_error = ""
    if not _has_service_key():
        st.session_state.last_profile_error = (
            "The preparation service isn't configured right now. Please try again later."
        )
        return False

    resume_file = st.session_state.resume_file_obj
    jd_file = st.session_state.jd_file_obj
    jd_pasted = st.session_state.jd_pasted_text
    company_name = st.session_state.company_name
    job_role = st.session_state.job_role

    if resume_file is None:
        st.session_state.last_profile_error = "Please add your resume before starting the review."
        return False
    if jd_file is None and not (jd_pasted or "").strip():
        st.session_state.last_profile_error = "Please upload or paste the job description before starting the review."
        return False

    sig = compute_files_signature([resume_file, jd_file], company_name.strip(), job_role.strip(), (jd_pasted or "").strip())
    if st.session_state.profile_signature == sig and _has_profile():
        record_perf_event(st.session_state.perf_log, "Profile review", 0.0, llm_calls=0, cache_status="HIT")
        if redirect_on_success:
            st.session_state.pending_page = "Overview"
            st.rerun()
        return True

    with st.status("We're reviewing your background and the role requirements...", expanded=True) as status:
        st.caption("We're reviewing your background and the role requirements to help you focus on the right topics.")
        try:
            t_ext = time.perf_counter()
            r_hash = sha256_bytes(resume_file.getvalue())
            if r_hash in st.session_state.resume_text_cache:
                resume_text = st.session_state.resume_text_cache[r_hash]
                r_lbl = "cached"
            else:
                st.write("Reviewing your resume...")
                resume_text = extract_resume_text(resume_file, redact_pii=True)
                st.session_state.resume_text_cache[r_hash] = resume_text
                r_lbl = "parsed"

            if jd_file is not None:
                j_hash = sha256_bytes(jd_file.getvalue())
                if j_hash in st.session_state.jd_text_cache:
                    jd_text = st.session_state.jd_text_cache[j_hash]
                    j_lbl = "cached"
                else:
                    st.write("Understanding the job requirements...")
                    jd_text = extract_jd_text(uploaded_file=jd_file, pasted_text="")
                    st.session_state.jd_text_cache[j_hash] = jd_text
                    j_lbl = "parsed"
            else:
                st.write("Understanding the job requirements...")
                jd_text = extract_jd_text(uploaded_file=None, pasted_text=jd_pasted)
                j_lbl = "pasted"
            ext_ms = (time.perf_counter() - t_ext) * 1000.0

            st.write("Comparing your skills with the role...")
            t_llm = time.perf_counter()
            (resume_analysis, jd_analysis), used_model = call_with_model_fallback(
                operation=lambda model_llm: analyze_resume_and_jd(
                    resume_text=resume_text,
                    jd_text=jd_text,
                    llm=model_llm,
                    company_name=company_name,
                    job_role=job_role,
                ),
                llm_factory=lambda m: get_reusable_llm(max_output_tokens=MAX_TOKENS_PROFILE, model_name=m),
            )
            llm_ms = (time.perf_counter() - t_llm) * 1000.0

            st.write("Identifying important preparation topics...")
            t_sg = time.perf_counter()
            skill_gap = analyze_skill_gap_deterministic(resume_analysis, jd_analysis)
            try:
                skill_gap, _ = call_with_model_fallback(
                    operation=lambda model_llm: enrich_skill_gap_with_recommendations(
                        skill_gap, resume_analysis, jd_analysis, model_llm
                    ),
                    llm_factory=lambda m: get_reusable_llm(max_output_tokens=MAX_TOKENS_PROFILE, model_name=m),
                    primary_model=used_model,
                )
                sg_calls = 1
            except Exception:
                # Keep deterministic skill comparison even if optional suggestions fail temporarily.
                sg_calls = 0
            sg_ms = (time.perf_counter() - t_sg) * 1000.0

            st.write("Getting your preparation overview ready...")
            st.session_state.resume_analysis = resume_analysis
            st.session_state.jd_analysis = jd_analysis
            st.session_state.skill_gap = skill_gap
            st.session_state.profile_signature = sig
            if not st.session_state.company_name and jd_analysis.company_name:
                st.session_state.company_name = jd_analysis.company_name
            if not st.session_state.job_role and jd_analysis.job_title:
                st.session_state.job_role = jd_analysis.job_title
            invalidate_dependent_outputs()

            record_perf_event(st.session_state.perf_log, "Text extraction", ext_ms, cache_status=f"{r_lbl}/{j_lbl}")
            record_perf_event(st.session_state.perf_log, "Parallel Resume+JD", llm_ms, llm_calls=2, cache_status="MISS")
            record_perf_event(st.session_state.perf_log, "Skill gap + advice", sg_ms, llm_calls=sg_calls, cache_status="MISS")
            status.update(label="Your preparation overview is ready.", state="complete")

            if redirect_on_success:
                st.session_state.pending_page = "Overview"
                st.rerun()
            return True
        except Exception as exc:
            msg = get_student_error_message(exc)
            st.session_state.last_profile_error = msg
            status.update(label="We couldn't complete the review.", state="error")
            st.error(msg)
            return False


def prepare_study_materials() -> bool:
    """Process uploaded study notes incrementally (SHA-256 dedup, hidden internals)."""
    study_files = st.session_state.study_file_objs
    chunk_size = int(st.session_state.chunk_size)
    chunk_overlap = int(st.session_state.chunk_overlap)

    if not study_files:
        st.warning("Add at least one PDF, TXT, or Markdown study document first.")
        return False

    index_cfg = (EMBEDDING_MODEL_NAME, chunk_size, chunk_overlap)
    sig = compute_files_signature(study_files, *index_cfg)
    if st.session_state.vector_store is not None and st.session_state.study_signature == sig:
        record_perf_event(st.session_state.perf_log, "Study notes prep", 0.0, cache_status="HIT")
        st.success("Your study materials are ready.")
        return True

    with st.status("Preparing your study materials...", expanded=False) as status:
        cfg_changed = st.session_state.study_index_config != index_cfg
        doc_cache: dict[str, dict[str, Any]] = {} if cfg_changed else dict(st.session_state.study_doc_cache)
        previous_hashes = set(doc_cache.keys())
        file_errors: dict[str, str] = {}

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
            st.write("Reading your new study notes...")
            for h, f in new_files:
                file_res = ingest_study_materials([f])
                if file_res.errors:
                    file_errors[f.name] = "We couldn't read this file. Please upload a text-based PDF, TXT, or Markdown file."
                    continue
                if not file_res.documents:
                    file_errors[f.name] = "This file didn't contain readable text."
                    continue
                chunks = split_documents(file_res.documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                if chunks:
                    for idx, ch in enumerate(chunks, start=1):
                        ch.metadata["chunk_id"] = f"{h[:6]}-c{idx:03d}"
                        ch.metadata["doc_hash"] = h
                    doc_cache[h] = {"name": f.name, "pages": file_res.total_pages, "chunks": chunks}
                    new_chunks_all.extend(chunks)

        st.session_state.study_file_errors = file_errors
        kept_hashes = [h for h, _ in current_entries if h in doc_cache]
        if not kept_hashes:
            status.update(label="We couldn't read your study materials.", state="error")
            st.error("We couldn't read these files. Please upload text-based PDF, TXT, or Markdown documents.")
            return False

        t_emb = time.perf_counter()
        try:
            st.write("Organizing your study notes...")
            embeddings = get_cached_embeddings(EMBEDDING_MODEL_NAME, EMBEDDING_BATCH_SIZE)
        except Exception as exc:
            status.update(label="We couldn't prepare your study materials.", state="error")
            st.error(get_student_error_message(exc))
            return False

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
                vector_store = add_chunks_to_vector_store(st.session_state.vector_store, new_chunks_all, embeddings)
                mode_lbl = "INCREMENTAL"
            else:
                vector_store = create_vector_store(all_chunks, embeddings)
                mode_lbl = "REBUILD"
        except Exception as exc:
            status.update(label="We couldn't finish organizing your notes.", state="error")
            st.error(get_student_error_message(exc))
            return False

        emb_ms = (time.perf_counter() - t_emb) * 1000.0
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

        record_perf_event(st.session_state.perf_log, f"FAISS {mode_lbl.lower()}", emb_ms, cache_status=mode_lbl)
        status.update(label="Your notes are ready. You can now ask questions about them.", state="complete")
        return True


def _clear_study_materials() -> None:
    st.session_state.study_file_objs = []
    st.session_state.study_file_errors = {}
    st.session_state.vector_store = None
    st.session_state.study_chunks = []
    st.session_state.study_sources = []
    st.session_state.study_pages = 0
    st.session_state.study_doc_cache = {}
    st.session_state.study_signature = None
    st.session_state.chat_messages = []
    st.session_state.pending_study_prompt = None
    st.session_state.upload_reset_counter += 1


# ---------------------------------------------------------------------------
# Sidebar Navigation (Clean, Student-Friendly — Zero Technical Status)
# ---------------------------------------------------------------------------


def render_sidebar() -> str:
    if st.session_state.pending_page:
        st.session_state.active_page = st.session_state.pending_page
        st.session_state.pending_page = None

    current = st.session_state.active_page
    if current not in ALL_NAV_LABELS:
        current = "Overview" if _has_profile() else "Welcome"
        st.session_state.active_page = current

    with st.sidebar:
        st.html(
            """
            <div class="ps-brand">
                <span class="ps-brand-mark">P</span>
                <span class="ps-brand-name">PrepSync</span>
            </div>
            """
        )

        # Getting Started shown when onboarding isn't completed yet (or while viewing Welcome/Setup).
        if not _has_profile() or current in {"Welcome", "Setup"}:
            st.html('<div class="ps-nav-group">Getting Started</div>')
            for label, icon in NAV_GETTING_STARTED:
                if st.button(
                    label,
                    icon=icon,
                    type="primary" if label == current else "tertiary",
                    width="stretch",
                    key=f"nav_{label}",
                ):
                    if label != current:
                        st.session_state.active_page = label
                        st.rerun()

        if _has_profile():
            st.html('<div class="ps-nav-group">My Preparation</div>')
            for label, icon in NAV_PREPARATION:
                if st.button(
                    label,
                    icon=icon,
                    type="primary" if label == current else "tertiary",
                    width="stretch",
                    key=f"nav_{label}",
                ):
                    if label != current:
                        st.session_state.active_page = label
                        st.rerun()

            st.html('<div class="ps-nav-group">Management</div>')
            for label, icon in NAV_MANAGEMENT:
                if st.button(
                    label,
                    icon=icon,
                    type="primary" if label == current else "tertiary",
                    width="stretch",
                    key=f"nav_{label}",
                ):
                    if label != current:
                        st.session_state.active_page = label
                        st.rerun()
        else:
            st.caption("Complete the short setup to unlock your personalized study workspace.")

        # Developer-only diagnostics (STRICTLY disabled for normal students).
        if _is_dev_mode():
            st.html('<div class="ps-nav-group">Developer Mode</div>')
            with st.expander("Diagnostics"):
                st.caption(f"Model: `{get_gemini_model()}`")
                st.caption(f"Key configured: `{_has_service_key()}`")
                st.caption(f"Chunks: `{len(st.session_state.study_chunks)}`")
                if st.session_state.perf_log:
                    st.dataframe(pd.DataFrame(st.session_state.perf_log[-8:]), hide_index=True)

    return st.session_state.active_page


# ---------------------------------------------------------------------------
# Welcome Page (First-Time & Returning Students)
# ---------------------------------------------------------------------------


def render_welcome_page() -> None:
    st.html(
        """
        <div class="ps-welcome-wrap">
            <h1 class="ps-welcome-title">Prepare smarter for your next interview.</h1>
            <p class="ps-welcome-lead">
                PrepSync helps you understand what a company expects, identify the skills you
                need to improve and create a personalized preparation plan based on your resume,
                job description and study materials.
            </p>
        </div>
        """
    )

    if _has_profile():
        company = st.session_state.jd_analysis.company_name or st.session_state.company_name or "your target company"
        with st.container(border=True):
            st.markdown(f"**Welcome back.** Your preparation for **{company}** is still open in this session.")
            c1, c2, _ = st.columns([1.2, 1.3, 2])
            if c1.button("Continue Preparation", type="primary", width="stretch"):
                go_to_page("Overview")
            if c2.button("Start New Preparation", type="secondary", width="stretch"):
                st.session_state.confirm_new_prep = True
                st.rerun()
        if st.session_state.confirm_new_prep:
            st.warning("Starting a new preparation will clear your current documents, skill review, study plan, practice questions, and conversation.")
            rc1, rc2, _ = st.columns([1, 1.2, 2.5])
            if rc1.button("Cancel", type="secondary", width="stretch"):
                st.session_state.confirm_new_prep = False
                st.rerun()
            if rc2.button("Clear and start new", type="primary", width="stretch"):
                start_new_preparation()
                st.rerun()
        st.space("medium")
    else:
        c1, c2, _ = st.columns([1.25, 1.35, 2.4])
        if c1.button("Start My Preparation", type="primary", width="stretch"):
            st.session_state.setup_step = 0
            go_to_page("Setup")
        if c2.button("Try with sample documents", type="secondary", width="stretch"):
            if load_sample_demo_data():
                go_to_page("Setup")
        st.space("medium")

    col_how, col_need = st.columns([1.45, 1])
    with col_how:
        st.html('<div class="ps-section-heading">How it works</div>')
        st.html(
            """
            <div class="ps-step-list">
                <div class="ps-step-row">
                    <span class="ps-step-index">1</span>
                    <div>
                        <div class="ps-step-title">Set your target</div>
                        <p class="ps-step-body">Tell us which company and job role you are preparing for.</p>
                    </div>
                </div>
                <div class="ps-step-row">
                    <span class="ps-step-index">2</span>
                    <div>
                        <div class="ps-step-title">Add your documents</div>
                        <p class="ps-step-body">Upload your resume and the job description so we can understand your background and the company's requirements.</p>
                    </div>
                </div>
                <div class="ps-step-row">
                    <span class="ps-step-index">3</span>
                    <div>
                        <div class="ps-step-title">Get your preparation plan</div>
                        <p class="ps-step-body">Discover your strengths, identify important topics and receive a personalized study schedule.</p>
                    </div>
                </div>
                <div class="ps-step-row">
                    <span class="ps-step-index">4</span>
                    <div>
                        <div class="ps-step-title">Learn and practice</div>
                        <p class="ps-step-body">Use your study materials, practice interview questions and prepare for your interview.</p>
                    </div>
                </div>
            </div>
            """
        )

    with col_need:
        st.html('<div class="ps-section-heading">What you will need</div>')
        st.markdown(
            "- Your latest resume (PDF or TXT)\n"
            "- The company's job description (file or pasted text)\n"
            "- Your available preparation time\n"
            "- Your study notes *(optional — you can add these later)*"
        )
        st.caption(
            "You do not need any technical background to use PrepSync. "
            "Your documents stay within this current session."
        )


# ---------------------------------------------------------------------------
# Guided 5-Step Setup Wizard
# ---------------------------------------------------------------------------


def _render_wizard_stepper(current_step: int) -> None:
    parts: list[str] = []
    for idx, label in enumerate(SETUP_STEPS):
        if idx < current_step:
            parts.append(f'<span class="ps-wiz-item ps-wiz-done">✓ {_esc(label)}</span>')
        elif idx == current_step:
            parts.append(f'<span class="ps-wiz-item ps-wiz-current">{idx + 1}. {_esc(label)}</span>')
        else:
            parts.append(f'<span class="ps-wiz-item">{idx + 1}. {_esc(label)}</span>')
        if idx < len(SETUP_STEPS) - 1:
            parts.append('<span class="ps-wiz-sep">→</span>')
    st.html(f'<div class="ps-wizard-steps">{"".join(parts)}</div>')


def render_setup_wizard() -> None:
    step = int(st.session_state.setup_step)
    step = max(0, min(step, len(SETUP_STEPS) - 1))
    st.session_state.setup_step = step
    suffix = st.session_state.upload_reset_counter

    _render_wizard_stepper(step)

    # Step 1: Target Role
    if step == 0:
        _render_page_header(
            "Which role are you preparing for?",
            "We'll use this information to personalize your preparation.",
            show_meta=False,
        )
        company = st.text_input(
            "Company name",
            value=st.session_state.company_name,
            placeholder="e.g., TIAA, Barclays, Microsoft",
        )
        role = st.text_input(
            "Job role",
            value=st.session_state.job_role,
            placeholder="e.g., Software Engineer, Technology Trainee, Backend Developer",
        )
        st.session_state.company_name = company
        st.session_state.job_role = role
        st.caption("If you leave either field blank, we can pick it up from the job description for you to confirm.")

        st.space("medium")
        b1, b2, _ = st.columns([0.9, 1.0, 3])
        if b1.button("Back", type="secondary", width="stretch"):
            go_to_page("Welcome")
        if b2.button("Continue", type="primary", width="stretch"):
            st.session_state.setup_step = 1
            st.rerun()

    # Step 2: Resume
    elif step == 1:
        _render_page_header(
            "Let's understand your background.",
            "Upload your latest resume so we can identify your skills, projects and experience.",
            show_meta=False,
        )
        uploaded = st.file_uploader(
            "Upload your resume (PDF or TXT)",
            type=["pdf", "txt"],
            accept_multiple_files=False,
            key=f"wiz_resume_{suffix}",
        )
        if uploaded is not None:
            st.session_state.resume_file_obj = _StoredFile(uploaded.name, uploaded.getvalue())

        if st.session_state.resume_file_obj is not None:
            rf = st.session_state.resume_file_obj
            st.success(f"Your resume has been added: **{rf.name}** ({_format_bytes(rf.size)})")
            if st.button("Remove resume", type="secondary"):
                st.session_state.resume_file_obj = None
                st.session_state.upload_reset_counter += 1
                st.rerun()

        st.space("medium")
        b1, b2, _ = st.columns([0.9, 1.0, 3])
        if b1.button("Back", type="secondary", width="stretch"):
            st.session_state.setup_step = 0
            st.rerun()
        if b2.button("Continue", type="primary", width="stretch"):
            if st.session_state.resume_file_obj is None:
                st.warning("Please upload your resume to continue.")
            else:
                st.session_state.setup_step = 2
                st.rerun()

    # Step 3: Job Description
    elif step == 2:
        _render_page_header(
            "What does the company expect?",
            "Add the job description so we can identify the skills and knowledge required for this role.",
            show_meta=False,
        )
        mode = st.radio(
            "How would you like to add it?",
            options=["Paste the job description", "Upload a job description file"],
            index=0 if st.session_state.jd_input_mode == "Paste the job description" else 1,
            horizontal=True,
            key=f"wiz_jd_mode_{suffix}",
        )
        st.session_state.jd_input_mode = mode

        if mode == "Upload a job description file":
            uploaded_jd = st.file_uploader(
                "Supported formats: PDF, TXT, or Markdown",
                type=["pdf", "txt", "md"],
                accept_multiple_files=False,
                key=f"wiz_jd_file_{suffix}",
            )
            if uploaded_jd is not None:
                st.session_state.jd_file_obj = _StoredFile(uploaded_jd.name, uploaded_jd.getvalue())
            if st.session_state.jd_file_obj is not None:
                jf = st.session_state.jd_file_obj
                st.success(f"Job description added: **{jf.name}** ({_format_bytes(jf.size)})")
                if st.button("Remove file", type="secondary"):
                    st.session_state.jd_file_obj = None
                    st.session_state.upload_reset_counter += 1
                    st.rerun()
        else:
            st.session_state.jd_pasted_text = st.text_area(
                "Job description text",
                value=st.session_state.jd_pasted_text,
                height=190,
                placeholder="Copy and paste the job description from the placement notice or career page...",
                key=f"wiz_jd_paste_{suffix}",
            )

        st.space("medium")
        b1, b2, _ = st.columns([0.9, 1.0, 3])
        if b1.button("Back", type="secondary", width="stretch"):
            st.session_state.setup_step = 1
            st.rerun()
        if b2.button("Continue", type="primary", width="stretch"):
            has_file = mode == "Upload a job description file" and st.session_state.jd_file_obj is not None
            has_text = mode == "Paste the job description" and len((st.session_state.jd_pasted_text or "").strip()) >= 20
            if not (has_file or has_text):
                st.warning("Please upload a job description file or paste meaningful job description text (at least a few words).")
            else:
                if mode == "Paste the job description":
                    st.session_state.jd_file_obj = None
                st.session_state.setup_step = 3
                st.rerun()

    # Step 4: Preparation Time
    elif step == 3:
        _render_page_header(
            "How much time do you have to prepare?",
            "Your study plan will be adjusted to fit your available time.",
            show_meta=False,
        )
        preset = st.radio(
            "Preparation duration",
            options=list(PREP_DAY_PRESETS.keys()),
            index=list(PREP_DAY_PRESETS.keys()).index(st.session_state.prep_preset)
            if st.session_state.prep_preset in PREP_DAY_PRESETS
            else 2,
            horizontal=True,
        )
        st.session_state.prep_preset = preset
        preset_days = PREP_DAY_PRESETS[preset]

        c1, c2 = st.columns(2)
        if preset_days is None:
            st.session_state.prep_days = int(
                c1.number_input("Number of days", MIN_PREP_DAYS, MAX_PREP_DAYS, int(st.session_state.prep_days), step=1)
            )
        else:
            st.session_state.prep_days = preset_days
            c1.markdown(f"**Selected duration:** {preset_days} day(s)")

        st.session_state.hours_per_day = float(
            c2.number_input("Study hours per day", MIN_HOURS_PER_DAY, MAX_HOURS_PER_DAY, float(st.session_state.hours_per_day), step=0.5)
        )
        st.caption(
            f"Total available study time: **{st.session_state.prep_days * st.session_state.hours_per_day:.1f} hours**. "
            "You can change this anytime without repeating setup."
        )

        st.space("medium")
        b1, b2, _ = st.columns([0.9, 1.0, 3])
        if b1.button("Back", type="secondary", width="stretch"):
            st.session_state.setup_step = 2
            st.rerun()
        if b2.button("Continue", type="primary", width="stretch"):
            st.session_state.setup_step = 4
            st.rerun()

    # Step 5: Review & Confirm
    else:
        _render_page_header(
            "You're ready to get started.",
            "Confirm your details below before we review your profile.",
            show_meta=False,
        )
        resume_label = st.session_state.resume_file_obj.name if st.session_state.resume_file_obj else "Not added"
        if st.session_state.jd_file_obj is not None:
            jd_label = st.session_state.jd_file_obj.name
        elif (st.session_state.jd_pasted_text or "").strip():
            jd_label = f"Pasted text ({len(st.session_state.jd_pasted_text.split())} words)"
        else:
            jd_label = "Not added"

        summary_rows = [
            ("Company", st.session_state.company_name or "Will detect from job description", 0),
            ("Target role", st.session_state.job_role or "Will detect from job description", 0),
            ("Your resume", resume_label, 1),
            ("Job description", jd_label, 2),
            ("Preparation duration", f"{st.session_state.prep_days} day(s)", 3),
            ("Daily study time", f"{st.session_state.hours_per_day:.1f} hours per day", 3),
        ]
        for label, value, target_step in summary_rows:
            c_lbl, c_val, c_ed = st.columns([1.2, 2.5, 0.7], vertical_alignment="center")
            c_lbl.markdown(f"**{label}**")
            c_val.write(value)
            if c_ed.button("Edit", type="secondary", width="stretch", key=f"edit_{label}"):
                st.session_state.setup_step = target_step
                st.rerun()

        _render_rule()
        st.caption(PRIVACY_NOTICE)

        if st.session_state.last_profile_error:
            st.error(st.session_state.last_profile_error)

        b1, b2, _ = st.columns([0.9, 1.4, 2.6])
        if b1.button("Back", type="secondary", width="stretch"):
            st.session_state.setup_step = 3
            st.rerun()
        btn_text = "Try Again" if st.session_state.last_profile_error else "Review My Profile"
        if b2.button(btn_text, type="primary", width="stretch"):
            run_profile_review(redirect_on_success=True)


# ---------------------------------------------------------------------------
# Preparation Overview (Primary Workspace)
# ---------------------------------------------------------------------------


def _build_skill_overview_chart(gap: Any) -> alt.Chart:
    data = pd.DataFrame(
        [
            {"Group": "Already on resume", "Count": len(gap.matched_required_skills), "Series": "Matched"},
            {"Group": "Focus areas", "Count": len(gap.missing_required_skills), "Series": "Focus"},
            {"Group": "Preferred (matched)", "Count": len(gap.matched_preferred_skills), "Series": "Pref"},
            {"Group": "Preferred (additional)", "Count": len(gap.missing_preferred_skills), "Series": "Extra"},
        ]
    )
    scale = alt.Scale(
        domain=["Matched", "Focus", "Pref", "Extra"],
        range=["#15803D", "#B45309", "#2563EB", "#94A3B8"],
    )
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, size=20)
        .encode(
            x=alt.X("Count:Q", title="Skills", axis=alt.Axis(tickMinStep=1, gridColor="#E2E8F0", labelColor="#64748B", titleColor="#64748B", domainColor="#E2E8F0")),
            y=alt.Y("Group:N", sort=None, title=None, axis=alt.Axis(labelColor="#334155", domainColor="transparent", ticks=False)),
            color=alt.Color("Series:N", scale=scale, legend=None),
            tooltip=["Group:N", "Count:Q"],
        )
        .properties(height=168, background="#FFFFFF")
        .configure_view(strokeWidth=0)
    )


def _build_daily_hours_chart(roadmap: Any) -> alt.Chart:
    day_totals: dict[int, float] = {d: 0.0 for d in range(1, roadmap.available_days + 1)}
    for s in roadmap.sessions:
        day_totals[s.day] = round(day_totals.get(s.day, 0.0) + s.duration_hours, 2)
    df = pd.DataFrame([{"Day": f"Day {d}", "Hours": hrs, "Limit": roadmap.hours_per_day} for d, hrs in day_totals.items()])
    bars = (
        alt.Chart(df)
        .mark_bar(color="#2563EB", cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=28)
        .encode(
            x=alt.X("Day:N", sort=list(df["Day"]), title=None, axis=alt.Axis(labelAngle=0, labelColor="#475569", domainColor="#E2E8F0")),
            y=alt.Y("Hours:Q", title="Hours", scale=alt.Scale(domain=[0, max(roadmap.hours_per_day * 1.2, df["Hours"].max() * 1.2, 1)]), axis=alt.Axis(gridColor="#E2E8F0", labelColor="#64748B", titleColor="#64748B")),
            tooltip=["Day:N", alt.Tooltip("Hours:Q", format=".1f"), alt.Tooltip("Limit:Q", title="Daily limit", format=".1f")],
        )
    )
    rule = alt.Chart(pd.DataFrame({"Limit": [roadmap.hours_per_day]})).mark_rule(color="#64748B", strokeDash=[4, 4], size=1.5).encode(y="Limit:Q")
    return (bars + rule).properties(height=180, background="#FFFFFF").configure_view(strokeWidth=0)


def render_overview_page() -> None:
    if not _has_profile():
        _render_page_header("Overview", "Start by telling us which company and role you are preparing for.", show_meta=False)
        if st.button("Start My Preparation", type="primary"):
            st.session_state.setup_step = 0
            go_to_page("Setup")
        return

    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap
    roadmap = st.session_state.roadmap
    company = jd.company_name or st.session_state.company_name or "your target role"
    role = jd.job_title or st.session_state.job_role or "Target role"
    total_hrs = st.session_state.prep_days * st.session_state.hours_per_day

    h_left, h_right = st.columns([3.2, 1], vertical_alignment="center")
    with h_left:
        st.html(
            f"""
            <div style="padding-top:0.25rem;">
                <h1 class="ps-page-title">{_esc(f"Your preparation for {company}")}</h1>
                <p class="ps-page-desc">{_esc(f"{role} · {st.session_state.prep_days} day(s), {total_hrs:.1f} total study hours available.")}</p>
            </div>
            """
        )
    with h_right:
        if st.button("Edit preparation details", type="secondary", width="stretch"):
            go_to_page("Preparation Settings")
    _render_rule()

    cov_val = f"{gap.required_skill_coverage:.1f}%" if gap.required_skill_coverage is not None else "Not available"
    cov_note = f"Required skill coverage based on your resume ({len(gap.matched_required_skills)} of {gap.total_required_skills})"
    _render_kpi_row(
        [
            ("Required skills covered", cov_val, cov_note),
            ("Skills to focus on", str(len(gap.missing_required_skills)), "Not yet mentioned in your resume"),
            ("Available preparation time", f"{total_hrs:.1f} hrs", f"{st.session_state.prep_days} day(s) × {st.session_state.hours_per_day:.1f} hrs/day"),
        ]
    )

    # Contextual "Your next step" section
    with st.container(border=True):
        if roadmap is None:
            st.markdown("**Your profile is ready.**")
            st.write("We've identified the important skills for your target role. Create your personalized study plan to organize your preparation.")
            if st.button("Create My Study Plan", type="primary"):
                go_to_page("Study Plan")
        else:
            next_session = next(
                (s for idx, s in enumerate(roadmap.sessions) if not st.session_state.roadmap_completed.get(idx, False)),
                None,
            )
            st.markdown("**Continue your preparation**")
            if next_session:
                st.write(f"Next up: **Day {next_session.day} — {next_session.topic}** ({_format_duration_minutes(next_session.duration_hours)}).")
            else:
                st.write("You've marked every topic in your current study plan as completed.")
            if st.button("View Study Plan", type="primary"):
                go_to_page("Study Plan")

    st.space("small")

    left, right = st.columns([1.25, 1])
    with left:
        st.html('<div class="ps-section-heading">Skills overview</div>')
        st.altair_chart(_build_skill_overview_chart(gap))
        st.caption("This shows documented skills on your resume compared with the job requirements — not interview readiness or selection probability.")
    with right:
        st.html('<div class="ps-section-heading">Preparation checklist</div>')
        st.caption("Track your own progress as you move through each stage.")
        done_count = 0
        for key, label in CHECKLIST_ITEMS:
            default_val = key == "profile"
            val = bool(st.session_state.checklist_completed.get(key, default_val))
            new_val = st.checkbox(label, value=val, key=f"chk_ov_{key}")
            st.session_state.checklist_completed[key] = new_val
            if new_val:
                done_count += 1
        st.progress(done_count / len(CHECKLIST_ITEMS), text=f"{done_count} of {len(CHECKLIST_ITEMS)} completed")


# ---------------------------------------------------------------------------
# My Skills Page
# ---------------------------------------------------------------------------


def render_my_skills_page() -> None:
    _render_page_header(
        "Understand your strengths and focus areas.",
        "We've compared the skills mentioned in your resume with the requirements of your target role.",
    )
    if not _has_profile():
        st.write("Start by setting up your preparation profile so we can compare your skills with the role.")
        if st.button("Start My Preparation", type="primary"):
            st.session_state.setup_step = 0
            go_to_page("Setup")
        return

    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap
    partial_set = {s.lower() for s in gap.partially_matched_skills}

    if gap.required_skill_coverage is not None:
        st.progress(
            min(1.0, gap.required_skill_coverage / 100.0),
            text=f"Required skill coverage based on your resume: {gap.required_skill_coverage:.1f}% ({len(gap.matched_required_skills)} of {gap.total_required_skills})",
        )
    else:
        st.caption("No mandatory skills were clearly listed in the job description.")

    _render_rule()

    # 1. Your strengths
    st.html('<div class="ps-section-heading">Your strengths</div>')
    if gap.matched_required_skills:
        strength_df = pd.DataFrame(
            [
                {
                    "Skill": s,
                    "Where it appears": _find_resume_evidence(s, resume),
                    "Status": "Mentioned in your resume",
                }
                for s in gap.matched_required_skills
            ]
        )
        st.dataframe(strength_df, hide_index=True)
    else:
        st.caption("No direct overlap was found with the mandatory skills listed.")

    if gap.strengths:
        for item in gap.strengths:
            st.write(f"- {item}")

    _render_rule()

    # 2. Skills to focus on
    st.html('<div class="ps-section-heading">Skills to focus on</div>')
    if gap.missing_required_skills:
        focus_df = pd.DataFrame(
            [
                {
                    "Skill": s,
                    "Importance": "Core requirement",
                    "Status": "Partially mentioned — worth strengthening" if s.lower() in partial_set else "Not mentioned in your resume",
                    "What to learn": f"Review fundamentals and common interview questions for {s}",
                    "Priority": "High",
                }
                for s in gap.missing_required_skills
            ]
        )
        st.dataframe(focus_df, hide_index=True)
        st.caption("A skill not listed in your resume doesn't mean you don't know it — consider revising it or adding it to your resume if you've used it.")
    else:
        st.write("All required skills mentioned in the job description appear on your resume. Focus on revision and project depth.")

    _render_rule()

    # 3. Additional skills
    st.html('<div class="ps-section-heading">Additional skills</div>')
    add_rows = [
        {
            "Skill": s,
            "Status": "Mentioned in your resume" if s in gap.matched_preferred_skills else "Not mentioned in your resume",
            "Note": "Nice-to-have skill that can strengthen your interview",
        }
        for s in (gap.matched_preferred_skills + gap.missing_preferred_skills)
    ]
    if add_rows:
        st.dataframe(pd.DataFrame(add_rows), hide_index=True)
    else:
        st.caption("No additional preferred skills were listed for this role.")

    if gap.actionable_recommendations:
        st.space("small")
        st.html('<div class="ps-subtle-heading">Suggested next actions</div>')
        for rec in gap.actionable_recommendations:
            st.write(f"- {rec}")

    with st.expander("Update extracted skills manually"):
        st.caption("If anything looks missing or incorrect, edit the lists below and update your review.")
        ec1, ec2, ec3 = st.columns(3)
        ed_res = ec1.text_area("Skills from your resume", value=", ".join(resume.technical_skills), height=90)
        ed_req = ec2.text_area("Required skills for the role", value=", ".join(jd.required_skills), height=90)
        ed_pref = ec3.text_area("Preferred skills", value=", ".join(jd.preferred_skills), height=90)
        if st.button("Save changes", type="secondary"):
            new_res = resume.model_copy(update={"technical_skills": _parse_csv_skills(ed_res)})
            new_jd = jd.model_copy(update={"required_skills": _parse_csv_skills(ed_req), "preferred_skills": _parse_csv_skills(ed_pref)})
            st.session_state.resume_analysis = new_res
            st.session_state.jd_analysis = new_jd
            st.session_state.skill_gap = analyze_skill_gap_deterministic(new_res, new_jd)
            invalidate_dependent_outputs()
            st.rerun()

    _render_rule()
    if st.button("Create My Study Plan", type="primary"):
        go_to_page("Study Plan")


# ---------------------------------------------------------------------------
# Study Plan Page
# ---------------------------------------------------------------------------


def render_study_plan_page() -> None:
    _render_page_header(
        "Study Plan",
        "A realistic day-wise schedule adjusted to your available preparation time.",
    )
    if not _has_profile():
        st.write("Start by setting up your preparation profile before creating a study plan.")
        if st.button("Start My Preparation", type="primary"):
            st.session_state.setup_step = 0
            go_to_page("Setup")
        return

    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap
    days = int(st.session_state.prep_days)
    hours = float(st.session_state.hours_per_day)
    roadmap = st.session_state.roadmap

    btn_label = "Regenerate Study Plan" if roadmap else "Create My Study Plan"
    if roadmap is None:
        c_gen, c_time, _ = st.columns([1.3, 1.2, 1.9])
        c_md = None
        c_csv = None
    else:
        c_gen, c_md, c_csv, c_time = st.columns([1.3, 1.0, 0.9, 1.2])

    if c_gen.button(btn_label, type="primary", width="stretch"):
        with st.spinner("Creating your personalized study plan..."):
            try:
                t_rm = time.perf_counter()
                new_rm, _ = call_with_model_fallback(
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
                st.session_state.roadmap = new_rm
                st.session_state.roadmap_signature = compute_text_signature(days, hours)
                st.session_state.roadmap_completed = {}
                record_perf_event(st.session_state.perf_log, "Study plan", (time.perf_counter() - t_rm) * 1000.0, llm_calls=1, cache_status="MISS")
                st.rerun()
            except Exception as exc:
                st.error(get_student_error_message(exc))

    if c_time.button("Change preparation time", type="secondary", width="stretch"):
        go_to_page("Preparation Settings")

    if roadmap is None:
        st.write("Your study plan hasn't been created yet. Create one based on your available preparation time.")
        st.caption(f"Current budget: {days} day(s), {hours:.1f} hrs/day ({days * hours:.1f} total hours).")
        return

    c_md.download_button("Download plan", data=roadmap_to_markdown(roadmap), file_name="prepsync_study_plan.md", mime="text/markdown", width="stretch")
    c_csv.download_button("Download CSV", data=roadmap_to_csv(roadmap), file_name="prepsync_study_plan.csv", mime="text/csv", width="stretch")

    if st.session_state.roadmap_signature != compute_text_signature(days, hours):
        st.warning("Your preparation time has changed. Click **Regenerate Study Plan** to fit the new schedule.")

    _render_kpi_row(
        [
            ("Preparation days", f"{roadmap.available_days} days", f"Up to {roadmap.hours_per_day:.1f} hrs per day"),
            ("Total study hours", f"{roadmap.total_available_hours:.1f} hrs", f"{roadmap.total_scheduled_hours:.1f} hrs scheduled"),
            ("Topics planned", str(len(roadmap.sessions)), f"{len(roadmap.deferred_topics)} set aside for later" if roadmap.deferred_topics else "All priority topics fit"),
        ]
    )

    completed = sum(1 for idx in range(len(roadmap.sessions)) if st.session_state.roadmap_completed.get(idx, False))
    if roadmap.sessions:
        st.progress(completed / len(roadmap.sessions), text=f"{completed} of {len(roadmap.sessions)} study topics completed")

    st.altair_chart(_build_daily_hours_chart(roadmap))
    _render_rule()

    current_day = None
    for idx, s in enumerate(roadmap.sessions):
        if s.day != current_day:
            current_day = s.day
            st.html(f'<div class="ps-section-heading">Day {s.day}</div>')
        checked = bool(st.session_state.roadmap_completed.get(idx, False))
        c_chk, c_txt, c_ask = st.columns([0.05, 0.72, 0.23], vertical_alignment="top")
        new_chk = c_chk.checkbox(f"Completed {s.topic}", value=checked, key=f"sp_chk_{idx}", label_visibility="collapsed")
        st.session_state.roadmap_completed[idx] = new_chk

        sub_str = ", ".join(s.subtopics) if s.subtopics else "Core concepts"
        c_txt.html(
            f"""
            <div style="padding-bottom:0.65rem;border-bottom:1px solid #E2E8F0;">
                <div class="ps-row-title" style="{'text-decoration:line-through;color:#64748B;' if new_chk else ''}">
                    {_esc(s.topic)} — {_format_duration_minutes(s.duration_hours)}
                </div>
                <div class="ps-row-meta">{_esc(s.learning_objective)}</div>
                <div class="ps-row-meta">Topics: {_esc(sub_str)}</div>
                {f'<div class="ps-row-meta">Activity: {_esc(s.practice_activity)}</div>' if s.practice_activity else ''}
            </div>
            """
        )
        if c_ask.button("Ask assistant", type="secondary", width="stretch", key=f"sp_ask_{idx}"):
            # Prefill the question without automatically making a request.
            st.session_state.study_input_prefill = f"Help me understand {s.topic} for my {jd.job_title or 'target role'} interview."
            go_to_page("Study Assistant")

    if roadmap.deferred_topics:
        _render_rule()
        st.html('<div class="ps-subtle-heading">Topics saved for later</div>')
        st.caption("These didn't fit inside your current preparation time:")
        st.write(", ".join(roadmap.deferred_topics))

    _render_rule()
    if st.button("Practice Interview Questions", type="primary"):
        go_to_page("Practice Questions")


# ---------------------------------------------------------------------------
# Practice Questions Page
# ---------------------------------------------------------------------------


def render_practice_questions_page() -> None:
    _render_page_header(
        "Practice questions relevant to your interview.",
        "Questions are personalized using your target role, resume and preparation priorities.",
    )
    if not _has_profile():
        st.write("Get personalized practice questions after setting up your preparation profile.")
        if st.button("Start My Preparation", type="primary"):
            st.session_state.setup_step = 0
            go_to_page("Setup")
        return

    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    c1, c2, c3, c4 = st.columns([2, 1.1, 0.9, 1.3], vertical_alignment="bottom")
    label_list = [lbl for lbl, _ in QUESTION_CATEGORY_OPTIONS]
    selected_label = c1.selectbox("Question category", options=label_list, index=0)
    difficulty = c2.selectbox("Difficulty", options=DIFFICULTY_LEVELS, index=1)
    num_q = c3.number_input("How many", min_value=2, max_value=15, value=6, step=1)
    gen_clicked = c4.button("Create Practice Questions", type="primary", width="stretch")

    if gen_clicked:
        with st.spinner("Preparing your practice questions..."):
            try:
                t_q = time.perf_counter()
                backend_cat = CATEGORY_LABEL_TO_BACKEND[selected_label]
                notes_docs = None
                if st.session_state.vector_store is not None:
                    hint = f"{jd.job_title} {' '.join(jd.required_skills[:5])} interview questions"
                    notes_docs = retrieve_relevant_chunks(st.session_state.vector_store, hint, top_k=3)
                (questions, llm_calls), _ = call_with_model_fallback(
                    operation=lambda model_llm: generate_interview_questions(
                        category=backend_cat,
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
                st.session_state.interview_questions = questions
                st.session_state.questions_meta = (selected_label, difficulty)
                record_perf_event(st.session_state.perf_log, "Practice questions", (time.perf_counter() - t_q) * 1000.0, llm_calls=llm_calls, cache_status="MISS")
            except Exception as exc:
                st.error(get_student_error_message(exc))

    questions = st.session_state.interview_questions
    if not questions:
        st.caption("Choose a category and click **Create Practice Questions** when you're ready.")
        return

    st.caption("Try answering each question before revealing the suggested answer. Predicted questions are tailored practice prompts, not confirmed past company questions.")
    t1, t2 = st.columns([3, 1], vertical_alignment="center")
    expand_all = t1.checkbox("Show all suggested answers", value=False)
    t2.download_button("Download questions", data=questions_to_markdown(questions, jd.company_name, jd.job_title), file_name="prepsync_practice_questions.md", mime="text/markdown", width="stretch")

    for idx, q in enumerate(questions, start=1):
        friendly_cat = CATEGORY_BACKEND_TO_LABEL.get(q.category, q.category)
        source_note = "From your uploaded notes" if q.evidence_type == "Documented Previous Question" else "Practice question"
        st.html(
            f"""
            <div class="ps-q-header">
                <div class="ps-q-meta">{_esc(friendly_cat)} · {_esc(q.difficulty)} · {_esc(source_note)}</div>
                <div class="ps-q-text">{idx}. {_esc(q.question)}</div>
            </div>
            """
        )
        if q.relevance:
            st.caption(f"Why this matters: {q.relevance}")
        with st.expander("Reveal suggested answer", expanded=expand_all):
            st.markdown(q.suggested_answer)
            if q.key_points:
                st.markdown("**Key points to remember**")
                for pt in q.key_points:
                    st.write(f"- {pt}")

    _render_rule()
    if st.button("Start Mock Interview", type="primary"):
        go_to_page("Mock Interview")


# ---------------------------------------------------------------------------
# Study Assistant Page (Zero RAG/Vector/Embedding Jargon)
# ---------------------------------------------------------------------------


def _render_note_references(sources: list[dict[str, Any]], cited_ids: list[int]) -> None:
    if not sources:
        return
    with st.expander("References from your notes", expanded=False):
        cited_set = set(cited_ids)
        for ref in sources:
            sid = ref["source_id"]
            page_part = f", page {ref['page']}" if ref.get("page") is not None else ""
            status = "Referenced above" if sid in cited_set else "Related excerpt"
            st.html(
                f"""
                <div class="ps-source-item">
                    <div class="ps-row-title">{_esc(ref['source_name'])}{_esc(page_part)}</div>
                    <div class="ps-row-meta">{status}</div>
                </div>
                """
            )
            st.caption(ref["content"])


def _render_assistant_entry(msg: dict[str, Any], is_latest: bool, msg_idx: int) -> None:
    st.markdown(msg["content"])
    if msg.get("is_general_only"):
        st.caption("General explanation (not taken from your uploaded notes)")
    if msg.get("general_knowledge_note"):
        with st.container(border=True):
            st.caption("**General explanation (not taken from your uploaded notes)**")
            st.markdown(msg["general_knowledge_note"])
    _render_note_references(msg.get("sources", []), msg.get("cited_source_ids", []))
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
            file_name="prepsync_answer.md",
            mime="text/markdown",
            key=f"dl_ans_{msg_idx}",
        )


def render_study_assistant_page() -> None:
    _render_page_header(
        "Study Assistant",
        "Ask questions about your study materials and get explanations tailored to your target role.",
    )
    has_notes = _has_study_materials()

    c_mode, c_gen, c_clr = st.columns([1.8, 1.8, 0.9], vertical_alignment="bottom")
    mode_labels = [lbl for lbl, _ in EXPLANATION_MODE_OPTIONS]
    chosen_mode_label = c_mode.selectbox("Answer style", options=mode_labels, index=0)
    backend_mode = MODE_LABEL_TO_BACKEND[chosen_mode_label]
    allow_general = c_gen.checkbox("Include general explanations if notes don't cover a topic", value=False)
    if c_clr.button("Clear chat", type="secondary", width="stretch", disabled=not st.session_state.chat_messages):
        st.session_state.chat_messages = []
        st.session_state.pending_study_prompt = None
        st.rerun()

    _render_rule()

    if not has_notes and not allow_general:
        st.html('<div class="ps-section-heading">Add your study materials</div>')
        st.write(
            "Upload your notes, interview questions or technical documents to get explanations "
            "based on your own learning resources. Supported formats: PDF, TXT and Markdown."
        )
        c1, _ = st.columns([1.2, 3])
        if c1.button("Add Study Materials", type="primary", width="stretch"):
            go_to_page("My Documents")
        st.caption("Or check the box above if you'd like general explanations while you prepare without notes.")
        return

    # Prefilled question coming from Study Plan (never auto-sends!).
    if st.session_state.study_input_prefill:
        prefill_text = st.session_state.study_input_prefill
        with st.container(border=True):
            st.write(f"**Suggested question from your study plan:** {prefill_text}")
            pc1, pc2, _ = st.columns([1.1, 0.8, 2.5])
            if pc1.button("Ask this question", type="primary", width="stretch"):
                st.session_state.pending_study_prompt = prefill_text
                st.session_state.study_input_prefill = ""
                st.rerun()
            if pc2.button("Dismiss", type="secondary", width="stretch"):
                st.session_state.study_input_prefill = ""
                st.rerun()

    if not st.session_state.chat_messages:
        if has_notes:
            st.write("**Your study materials are ready.** What would you like to learn today?")
        else:
            st.write("General explanation mode is active (answers won't cite uploaded notes).")
        st.space("small")
        for idx, sq in enumerate(STUDENT_STARTER_QUESTIONS):
            if st.button(sq, type="secondary", key=f"sq_{idx}"):
                st.session_state.pending_study_prompt = sq
                st.rerun()

    total = len(st.session_state.chat_messages)
    for idx, msg in enumerate(st.session_state.chat_messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_assistant_entry(msg, is_latest=(idx == total - 1), msg_idx=idx)

    prompt = st.chat_input("Ask a question about your notes or target role...")
    if st.session_state.pending_study_prompt:
        prompt = st.session_state.pending_study_prompt
        st.session_state.pending_study_prompt = None

    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                llm = get_reusable_llm(max_output_tokens=MAX_TOKENS_RAG, streaming=True)
                resume = st.session_state.resume_analysis
                jd = st.session_state.jd_analysis
                company = (jd.company_name if jd else "") or st.session_state.company_name
                role = (jd.job_title if jd else "") or st.session_state.job_role
                profile_summary = summarize_profile_for_prompt(resume, query=prompt) if resume else ""
                jd_summary = summarize_jd_for_prompt(jd, query=prompt) if jd else ""

                with st.spinner("Finding relevant information..."):
                    token_gen, meta = stream_study_answer(
                        question=prompt,
                        vector_store=st.session_state.vector_store,
                        llm=llm,
                        top_k=int(st.session_state.top_k),
                        chat_history=st.session_state.chat_messages[:-1],
                        explanation_mode=backend_mode,
                        company_name=company,
                        job_role=role,
                        profile_summary=profile_summary,
                        jd_summary=jd_summary,
                        allow_general_knowledge=allow_general,
                    )

                streamed = st.write_stream(token_gen)
                final_text = str(streamed or "").strip() or meta["answer"] or INSUFFICIENT_INFO_MESSAGE
                raw_general = (meta.get("general_knowledge_note") or "").strip()
                is_general_only = bool(raw_general and raw_general == final_text)
                separate_general = "" if is_general_only else raw_general
                record_perf_event(
                    st.session_state.perf_log,
                    "Study Assistant",
                    meta["response_time"] * 1000.0,
                    llm_calls=meta["llm_calls"],
                    ttft_ms=meta["ttft_ms"],
                )
                msg_entry = {
                    "role": "assistant",
                    "content": final_text,
                    "general_knowledge_note": separate_general,
                    "is_general_only": is_general_only,
                    "question": prompt,
                    "sources": meta["sources"],
                    "cited_source_ids": meta["cited_source_ids"],
                    "response_time": meta["response_time"],
                }
                st.session_state.chat_messages.append(msg_entry)
                if is_general_only:
                    st.caption("General explanation (not taken from your uploaded notes)")
                if separate_general:
                    with st.container(border=True):
                        st.caption("**General explanation (not taken from your uploaded notes)**")
                        st.markdown(separate_general)
                _render_note_references(meta["sources"], meta["cited_source_ids"])
                st.download_button(
                    "Download answer",
                    data=build_answer_markdown_export(
                        question=prompt,
                        answer=final_text,
                        sources=meta["sources"],
                        cited_ids=meta["cited_source_ids"],
                        general_note=separate_general,
                        response_time=meta["response_time"],
                    ),
                    file_name="prepsync_answer.md",
                    mime="text/markdown",
                    key=f"dl_ans_{len(st.session_state.chat_messages) - 1}",
                )
            except Exception as exc:
                friendly = get_student_error_message(exc)
                st.error(friendly)
                st.session_state.chat_messages.append({"role": "assistant", "content": friendly})


# ---------------------------------------------------------------------------
# Mock Interview Page
# ---------------------------------------------------------------------------


def render_mock_interview_page() -> None:
    _render_page_header(
        "Mock Interview",
        "Practice answering one question at a time and receive constructive written feedback. Scores are practice estimates only.",
    )
    if not _has_profile():
        st.write("Set up your preparation profile first to start a mock interview.")
        if st.button("Start My Preparation", type="primary"):
            st.session_state.setup_step = 0
            go_to_page("Setup")
        return

    resume = st.session_state.resume_analysis
    jd = st.session_state.jd_analysis
    gap = st.session_state.skill_gap

    if st.session_state.mock_history:
        scores = [item["feedback"].practice_score for item in st.session_state.mock_history]
        _render_kpi_row(
            [
                ("Questions practiced", str(len(scores)), "This session"),
                ("Average practice score", f"{sum(scores) / len(scores):.1f} / 10", "Estimate for practice only"),
                ("Latest score", f"{scores[-1]} / 10", "Most recent response"),
            ]
        )

    c_type, c_btn, _ = st.columns([1.8, 1.1, 2], vertical_alignment="bottom")
    type_labels = [lbl for lbl, _ in MOCK_TYPE_OPTIONS]
    chosen_type = c_type.selectbox("Interview focus", options=type_labels)
    backend_type = MOCK_LABEL_TO_BACKEND[chosen_type]
    start_lbl = "Next Question" if st.session_state.mock_current_q else "Start Mock Interview"
    if c_btn.button(start_lbl, type="primary", width="stretch"):
        with st.spinner("Preparing your next question..."):
            try:
                asked = [item["question"] for item in st.session_state.mock_history]
                if st.session_state.mock_current_q:
                    asked.append(st.session_state.mock_current_q.question)
                q, _ = call_with_model_fallback(
                    operation=lambda model_llm: generate_mock_question(
                        interview_type=backend_type,
                        resume=resume,
                        jd=jd,
                        skill_gap=gap,
                        asked_questions=asked,
                        llm=model_llm,
                    ),
                    llm_factory=lambda m: get_reusable_llm(max_output_tokens=MAX_TOKENS_MOCK, model_name=m),
                )
                st.session_state.mock_current_q = q
                st.session_state.mock_current_type = backend_type
                st.session_state.mock_last_feedback = None
            except Exception as exc:
                st.error(get_student_error_message(exc))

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

        with st.form("mock_form", clear_on_submit=False):
            student_answer = st.text_area("Your answer", height=140, placeholder="Write your response here...")
            submitted = st.form_submit_button("Submit Answer", type="primary")
        if submitted:
            with st.spinner("Reviewing your answer..."):
                try:
                    fb, _ = call_with_model_fallback(
                        operation=lambda model_llm: evaluate_mock_answer(
                            interview_type=st.session_state.mock_current_type,
                            question=current_q.question,
                            student_answer=student_answer,
                            jd=jd,
                            llm=model_llm,
                        ),
                        llm_factory=lambda m: get_reusable_llm(max_output_tokens=MAX_TOKENS_MOCK, model_name=m),
                    )
                    st.session_state.mock_last_feedback = fb
                    st.session_state.mock_history.append(
                        {"question": current_q.question, "category": current_q.category, "feedback": fb}
                    )
                except Exception as exc:
                    st.error(get_student_error_message(exc))

    fb = st.session_state.mock_last_feedback
    if fb is not None:
        _render_rule()
        st.html(f'<div class="ps-section-heading">Feedback — {fb.practice_score} / 10 (practice estimate)</div>')
        st.progress(fb.practice_score / 10.0)
        f1, f2, f3 = st.columns(3)
        f1.markdown(f"**Technical correctness**\n\n{fb.technical_correctness}")
        f2.markdown(f"**Completeness**\n\n{fb.completeness}")
        f3.markdown(f"**Clarity**\n\n{fb.clarity}")
        if fb.missing_points:
            st.markdown("**Points to add**")
            for pt in fb.missing_points:
                st.write(f"- {pt}")
        if fb.improvement_suggestions:
            st.markdown("**Suggestions**")
            for tip in fb.improvement_suggestions:
                st.write(f"- {tip}")
        if fb.improved_answer:
            with st.expander("See a stronger answer"):
                st.markdown(fb.improved_answer)


# ---------------------------------------------------------------------------
# My Documents Page (Zero Vector/Chunk/Index Jargon)
# ---------------------------------------------------------------------------


def render_my_documents_page() -> None:
    _render_page_header(
        "My Documents",
        "Manage your resume, job description and study materials. Replacing your resume or job description requires updating your profile review.",
    )
    suffix = st.session_state.upload_reset_counter

    # 1. Your resume
    st.html('<div class="ps-section-heading">Your resume</div>')
    if st.session_state.resume_file_obj is not None:
        rf = st.session_state.resume_file_obj
        res_status = "Ready to use" if _has_profile() else "Added"
        res_cls = "ps-status-ok" if _has_profile() else "ps-status-muted"
        st.html(
            f"""
            <div class="ps-list-row">
                <div>
                    <div class="ps-row-title">{_esc(rf.name)}</div>
                    <div class="ps-row-meta">Resume · {_format_bytes(rf.size)}</div>
                </div>
                <div class="ps-row-side"><span class="ps-status {res_cls}">{res_status}</span></div>
            </div>
            """
        )
    new_resume = st.file_uploader("Replace or upload resume (PDF or TXT)", type=["pdf", "txt"], key=f"doc_res_{suffix}")
    if new_resume is not None:
        st.session_state.resume_file_obj = _StoredFile(new_resume.name, new_resume.getvalue())
        st.info("Your resume was updated. Click **Update Profile Review** below to refresh your skills and study plan.")
    if st.button("Update Profile Review", type="primary"):
        ok = run_profile_review(redirect_on_success=False)
        if not ok and st.session_state.last_profile_error:
            st.error(st.session_state.last_profile_error)

    _render_rule()

    # 2. Job description
    st.html('<div class="ps-section-heading">Job description</div>')
    if st.session_state.jd_file_obj is not None:
        jf = st.session_state.jd_file_obj
        st.html(
            f"""
            <div class="ps-list-row">
                <div>
                    <div class="ps-row-title">{_esc(jf.name)}</div>
                    <div class="ps-row-meta">Job description · {_format_bytes(jf.size)}</div>
                </div>
                <div class="ps-row-side"><span class="ps-status ps-status-ok">Ready to use</span></div>
            </div>
            """
        )
    elif (st.session_state.jd_pasted_text or "").strip():
        st.caption(f"Currently using pasted job description ({len(st.session_state.jd_pasted_text.split())} words).")
    if st.button("Edit job description in Setup", type="secondary"):
        st.session_state.setup_step = 2
        go_to_page("Setup")

    _render_rule()

    # 3. Study materials
    st.html('<div class="ps-section-heading">Study materials</div>')
    st.caption("Upload lecture notes, interview questions or technical documents (PDF, TXT or Markdown).")
    new_notes = st.file_uploader(
        "Add study materials",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key=f"doc_notes_{suffix}",
    )
    if new_notes:
        st.session_state.study_file_objs = [_StoredFile(f.name, f.getvalue()) for f in new_notes]

    if st.session_state.study_file_objs:
        ready_names = set(st.session_state.study_sources)
        errors = st.session_state.study_file_errors
        for f in st.session_state.study_file_objs:
            if f.name in errors:
                status_text, status_cls = "Couldn't read this file", "ps-status-err"
            elif f.name in ready_names:
                status_text, status_cls = "Ready to use", "ps-status-ok"
            else:
                status_text, status_cls = "Added", "ps-status-muted"
            st.html(
                f"""
                <div class="ps-list-row">
                    <div>
                        <div class="ps-row-title">{_esc(f.name)}</div>
                        <div class="ps-row-meta">Study material · {_format_bytes(f.size)}</div>
                    </div>
                    <div class="ps-row-side"><span class="ps-status {status_cls}">{status_text}</span></div>
                </div>
                """
            )
            if f.name in errors:
                st.caption(errors[f.name])

        c1, c2, _ = st.columns([1.2, 1.2, 2.2])
        if c1.button("Prepare Study Materials", type="primary", width="stretch"):
            prepare_study_materials()
        if c2.button("Remove Study Materials", type="secondary", width="stretch"):
            _clear_study_materials()
            st.rerun()
    else:
        st.caption("No study materials added yet.")

    if _has_study_materials():
        st.space("small")
        st.success("Your notes are ready. You can now ask questions about them in Study Assistant.")
        if st.button("Open Study Assistant", type="secondary"):
            go_to_page("Study Assistant")


# ---------------------------------------------------------------------------
# Preparation Settings Page
# ---------------------------------------------------------------------------


def render_settings_page() -> None:
    _render_page_header(
        "Preparation Settings",
        "Adjust your target role and available study time without repeating setup.",
    )
    c1, c2 = st.columns(2)
    st.session_state.company_name = c1.text_input("Company name", value=st.session_state.company_name)
    st.session_state.job_role = c2.text_input("Job role", value=st.session_state.job_role)

    c3, c4 = st.columns(2)
    st.session_state.prep_days = int(c3.number_input("Available preparation days", MIN_PREP_DAYS, MAX_PREP_DAYS, int(st.session_state.prep_days), step=1))
    st.session_state.prep_preset = {1: "1 day", 3: "3 days", 7: "7 days", 14: "14 days"}.get(st.session_state.prep_days, "Custom")
    st.session_state.hours_per_day = float(c4.number_input("Study hours per day", MIN_HOURS_PER_DAY, MAX_HOURS_PER_DAY, float(st.session_state.hours_per_day), step=0.5))

    st.caption(
        f"Total study time: {st.session_state.prep_days * st.session_state.hours_per_day:.1f} hours. "
        "Updating preparation time does not require reviewing your resume again — simply regenerate your Study Plan when ready."
    )

    if st.button("Save and go to Study Plan", type="primary"):
        if st.session_state.jd_analysis is not None:
            st.session_state.jd_analysis = st.session_state.jd_analysis.model_copy(
                update={
                    "company_name": st.session_state.company_name.strip() or st.session_state.jd_analysis.company_name,
                    "job_title": st.session_state.job_role.strip() or st.session_state.jd_analysis.job_title,
                }
            )
        go_to_page("Study Plan")

    _render_rule()
    st.html('<div class="ps-section-heading">Privacy</div>')
    st.write(PRIVACY_NOTICE)

    _render_rule()
    st.html('<div class="ps-section-heading">Start a new preparation</div>')
    st.caption("This will remove your current resume, job description, study materials, skill review, study plan, practice questions, and conversation from this session.")
    if not st.session_state.confirm_new_prep:
        if st.button("Start New Preparation", type="secondary"):
            st.session_state.confirm_new_prep = True
            st.rerun()
    else:
        st.warning("Are you sure? All current session data will be cleared.")
        rc1, rc2, _ = st.columns([1, 1.2, 2.5])
        if rc1.button("Cancel", type="secondary", width="stretch"):
            st.session_state.confirm_new_prep = False
            st.rerun()
        if rc2.button("Confirm and start new", type="primary", width="stretch"):
            start_new_preparation()
            st.rerun()


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    init_session_state()
    st.html(_LIGHT_CSS)
    page = render_sidebar()

    router = {
        "Welcome": render_welcome_page,
        "Setup": render_setup_wizard,
        "Overview": render_overview_page,
        "My Skills": render_my_skills_page,
        "Study Plan": render_study_plan_page,
        "Practice Questions": render_practice_questions_page,
        "Study Assistant": render_study_assistant_page,
        "Mock Interview": render_mock_interview_page,
        "My Documents": render_my_documents_page,
        "Preparation Settings": render_settings_page,
    }
    router[page]()


if __name__ == "__main__":
    main()
