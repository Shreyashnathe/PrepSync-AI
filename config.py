"""Centralized configuration and performance-tuned settings for PrepSync AI."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from a local .env file if present.
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Application Branding
APP_NAME = "PrepSync AI"
APP_TAGLINE = "Personalized preparation for your next interview."
APP_DESCRIPTION = (
    "PrepSync helps you understand what a company expects, identify the skills you need "
    "to improve and create a personalized preparation plan based on your resume, job "
    "description and study materials."
)

# Developer-only diagnostic mode (always OFF for normal students).
DEVELOPER_MODE = os.getenv("DEVELOPER_MODE", "false").strip().lower() in {"1", "true", "yes"}

# Google Gemini API Configuration (verified fast active Flash-Lite model by default)
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
# Ordered backup models used automatically only on transient 503/504 load spikes.
FALLBACK_GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3-flash-preview")
DEFAULT_TEMPERATURE = 0.2  # Low temperature for consistent structured outputs & technical answers.
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

# Task-specific output token caps to prevent runaway generation latency & cost.
MAX_TOKENS_PROFILE = 1536
MAX_TOKENS_SKILL_RECS = 700
MAX_TOKENS_ROADMAP = 2200
MAX_TOKENS_QUESTIONS = 2200
MAX_TOKENS_RAG = 1000
MAX_TOKENS_REWRITE = 96
MAX_TOKENS_MOCK = 700

# Local Hugging Face Embedding Model (runs locally on CPU — no paid embedding API needed).
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 32  # Batched CPU inference avoids per-chunk overhead.

# Text Chunking Defaults (tuned within 800-1000 / 100-150 for leaner chunks & lower overlap bloat).
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120
MIN_CHUNK_SIZE = 200
MAX_CHUNK_SIZE = 4000
MIN_CHUNK_OVERLAP = 0
MAX_CHUNK_OVERLAP = 1000

# Retrieval Defaults
DEFAULT_TOP_K = 4
MIN_TOP_K = 1
MAX_TOP_K = 10
DEDUP_SIMILARITY_THRESHOLD = 0.80  # Filter near-duplicate overlapping chunks from context.

# Preparation Time Limits
DEFAULT_PREP_DAYS = 7
MIN_PREP_DAYS = 1
MAX_PREP_DAYS = 90
DEFAULT_HOURS_PER_DAY = 3.0
MIN_HOURS_PER_DAY = 0.5
MAX_HOURS_PER_DAY = 14.0

# Conversation & Context Limits (bounded to reduce prompt tokens and latency).
MAX_HISTORY_TURNS = 3
MAX_HISTORY_MSG_CHARS = 450
MAX_CONTEXT_CHARS_PER_CHUNK = 1200
MAX_TOTAL_RAG_CONTEXT_CHARS = 4500
MAX_PROFILE_TEXT_CHARS = 24_000

# Bounded concurrency for parallel LLM calls (avoids hitting free/tier rate limits).
MAX_PARALLEL_LLM_CALLS = 3

# Upload Security Limits
RESUME_ALLOWED_EXTENSIONS = (".pdf", ".txt")
JD_ALLOWED_EXTENSIONS = (".pdf", ".txt", ".md")
STUDY_ALLOWED_EXTENSIONS = (".pdf", ".txt", ".md")
ALLOWED_EXTENSIONS = (".pdf", ".txt", ".md")
MAX_FILE_SIZE_MB = 20

# Grounding fallback message when study notes lack sufficient evidence.
INSUFFICIENT_INFO_MESSAGE = (
    "Your uploaded study materials do not contain enough information to answer this question."
)

# Interview Question Generator Configuration
QUESTION_CATEGORIES = [
    "All Categories (Balanced)",
    "Technical & Project (Parallel)",
    "Job Description Technical",
    "Resume-Based",
    "Project-Based",
    "Internship & Experience",
    "Skill Gap-Based",
    "Scenario-Based Technical",
    "HR & Behavioral",
]

DIFFICULTY_LEVELS = ["Beginner", "Intermediate", "Advanced"]

EXPLANATION_MODES = [
    "Interview-ready answer",
    "Beginner-friendly explanation",
    "Detailed technical explanation",
]

MOCK_INTERVIEW_TYPES = [
    "Mixed interview",
    "Technical interview",
    "Resume-based interview",
    "Project-based interview",
    "HR interview",
]

SUGGESTED_STUDY_QUESTIONS = [
    "Explain the highest-priority missing skill for my target role in simple terms.",
    "How should I explain my project architecture during a technical interview?",
    "Give me an interview-ready summary of key concepts from my uploaded notes.",
    "What common mistakes should I avoid for topics covered in my study materials?",
]

# Privacy notice shown to students in plain language.
PRIVACY_NOTICE = (
    "Relevant text from your resume (with detected email addresses, phone numbers and "
    "personal links removed), job description and study materials is sent to the "
    "configured AI service to prepare personalized results. Your files stay in this "
    "current session and are not permanently saved."
)


def _read_setting(name: str, default: str = "") -> str:
    """Read config from environment variables first, falling back to Streamlit secrets."""
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        # Safe fallback when running outside Streamlit or without a secrets.toml file.
        pass
    return default


def get_google_api_key() -> str:
    """Return the configured Gemini API key from env vars or Streamlit secrets."""
    return _read_setting("GOOGLE_API_KEY", "")


def get_gemini_model() -> str:
    """Return the configured Gemini model name from env vars or Streamlit secrets."""
    return _read_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL
