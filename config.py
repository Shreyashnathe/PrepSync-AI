"""Centralized configuration and environment settings for PrepSync AI."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from a local .env file if present.
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Application Branding
APP_NAME = "PrepSync AI"
APP_TAGLINE = "Personalized Preparation for Every Company and Every Role."
APP_DESCRIPTION = (
    "Analyze your resume against a target job description, uncover documented skill gaps, "
    "build a realistic day-wise study roadmap, practice tailored interview questions, "
    "and chat with a RAG-powered assistant grounded in your own study notes."
)

# Google Gemini API Configuration
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
DEFAULT_TEMPERATURE = 0.2  # Low temperature for consistent structured outputs and technical accuracy.

# Local Hugging Face Embedding Model (runs locally on CPU — no paid embedding API needed).
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Text Chunking Defaults (characters)
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
MIN_CHUNK_SIZE = 200
MAX_CHUNK_SIZE = 4000
MIN_CHUNK_OVERLAP = 0
MAX_CHUNK_OVERLAP = 1000

# Retrieval Defaults
DEFAULT_TOP_K = 4
MIN_TOP_K = 1
MAX_TOP_K = 10

# Preparation Time Limits
DEFAULT_PREP_DAYS = 7
MIN_PREP_DAYS = 1
MAX_PREP_DAYS = 90
DEFAULT_HOURS_PER_DAY = 3.0
MIN_HOURS_PER_DAY = 0.5
MAX_HOURS_PER_DAY = 14.0

# Conversation & Context Limits
MAX_HISTORY_TURNS = 4
MAX_HISTORY_MSG_CHARS = 600
MAX_CONTEXT_CHARS_PER_CHUNK = 2000
MAX_PROFILE_TEXT_CHARS = 30_000  # Keep resume/JD prompt inputs bounded.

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

PRIVACY_NOTICE = (
    "Privacy notice: Relevant text from your uploaded resume (with detected emails, phone "
    "numbers, and personal URLs redacted), job description, and retrieved study-note chunks "
    "are sent to the configured Google Gemini API for analysis. Files stay inside your current "
    "session and are not saved permanently by this app."
)


def get_google_api_key() -> str:
    """Return the configured Gemini API key from environment variables."""
    return os.getenv("GOOGLE_API_KEY", "").strip()


def get_gemini_model() -> str:
    """Return the configured Gemini model name from environment variables."""
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
