"""Shared utilities for validation, privacy redaction, formatting, exports, and error handling."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
from pathlib import Path
from typing import Any, Sequence

from langchain_core.documents import Document

from config import (
    ALLOWED_EXTENSIONS,
    MAX_CONTEXT_CHARS_PER_CHUNK,
    MAX_FILE_SIZE_MB,
    MAX_HISTORY_MSG_CHARS,
    MAX_HISTORY_TURNS,
    MAX_TOTAL_RAG_CONTEXT_CHARS,
)

# Common placeholder values users forget to replace in .env
_PLACEHOLDER_API_KEYS = {
    "",
    "your_google_api_key_here",
    "your_api_key_here",
    "YOUR_API_KEY",
    "REPLACE_ME",
}

_SOURCE_CITATION_PATTERN = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)

# Conservative PII redaction patterns to avoid sending unnecessary contact info to the LLM.
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\d{3,5}[\s.-]?\d{3,5}(?!\w)"
)
_PERSONAL_URL_PATTERN = re.compile(
    r"https?://(?:www\.)?(?:linkedin\.com|github\.com|gitlab\.com|portfolio\.[\w.-]+)\S*",
    re.IGNORECASE,
)


def is_valid_api_key(api_key: str | None) -> bool:
    """Return True if an API key string is present and not a placeholder."""
    if not api_key:
        return False
    cleaned = api_key.strip()
    if cleaned in _PLACEHOLDER_API_KEYS:
        return False
    if cleaned.lower().startswith("your_") and cleaned.lower().endswith("_here"):
        return False
    return len(cleaned) >= 10


def validate_uploaded_file(
    uploaded_file: Any,
    allowed_extensions: Sequence[str] = ALLOWED_EXTENSIONS,
    max_size_mb: int = MAX_FILE_SIZE_MB,
) -> tuple[bool, str]:
    """Validate an uploaded file's extension, non-emptiness, and size limit."""
    filename = getattr(uploaded_file, "name", "") or ""
    if not filename:
        return False, "One of the uploaded files has no filename."

    normalized_allowed = tuple(ext.lower() for ext in allowed_extensions)
    extension = Path(filename).suffix.lower()
    if extension not in normalized_allowed:
        allowed_str = ", ".join(normalized_allowed)
        return (
            False,
            f"Unsupported file type '{extension or 'unknown'}' for '{filename}'. "
            f"Allowed types: {allowed_str}.",
        )

    size_bytes = getattr(uploaded_file, "size", None)
    if size_bytes is None:
        size_bytes = len(uploaded_file.getvalue())

    if size_bytes == 0:
        return False, f"'{filename}' is empty (0 bytes)."

    max_bytes = max_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        return (
            False,
            f"'{filename}' exceeds the {max_size_mb} MB upload limit "
            f"({size_bytes / (1024 * 1024):.1f} MB).",
        )

    return True, ""


def validate_preparation_time(days: Any, hours_per_day: Any) -> tuple[bool, str]:
    """Validate student-entered preparation duration values."""
    try:
        d = int(days)
        h = float(hours_per_day)
    except (TypeError, ValueError):
        return False, "Preparation days and daily study hours must be valid numbers."

    if d < 1 or d > 90:
        return False, "Available preparation days must be between 1 and 90."
    if h < 0.5 or h > 14.0:
        return False, "Available study hours per day must be between 0.5 and 14.0."
    return True, ""


def redact_personal_contact_info(text: str) -> str:
    """Redact emails, phone numbers, and common personal profile URLs from resume text.

    This reduces unnecessary exposure of personal identifiers when calling the LLM API.
    """
    if not text:
        return ""
    scrubbed = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    scrubbed = _PERSONAL_URL_PATTERN.sub("[REDACTED_LINK]", scrubbed)

    def _replace_phone(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        # Avoid stripping short numbers like years (2025), GPA, or project metrics.
        if len(digits) >= 10:
            return "[REDACTED_PHONE]"
        return match.group(0)

    return _PHONE_PATTERN.sub(_replace_phone, scrubbed)


def truncate_text(text: str, max_chars: int) -> str:
    """Trim text cleanly to avoid overflowing prompt context budgets."""
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + "\n...[truncated]"


def sha256_bytes(data: bytes) -> str:
    """Compute a deterministic SHA-256 content hash for document deduplication."""
    return hashlib.sha256(data).hexdigest()


def extract_usage_tokens(message: Any) -> int | None:
    """Safely extract total token count from a LangChain AIMessage if exposed."""
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if isinstance(total, int):
            return total
    return None


def record_perf_event(
    perf_log: list[dict[str, Any]],
    operation: str,
    duration_ms: float,
    llm_calls: int = 0,
    cache_status: str = "",
    ttft_ms: float | None = None,
    tokens: int | None = None,
    max_entries: int = 40,
) -> None:
    """Append a lightweight timing entry without storing document content or secrets."""
    perf_log.append(
        {
            "Operation": operation,
            "Duration (ms)": round(duration_ms, 1),
            "LLM calls": llm_calls,
            "Cache": cache_status or "—",
            "TTFT (ms)": round(ttft_ms, 1) if ttft_ms is not None else "—",
            "Tokens": tokens if tokens is not None else "—",
        }
    )
    if len(perf_log) > max_entries:
        del perf_log[:-max_entries]


def format_docs_for_context(
    docs: Sequence[Document],
    max_chars_per_chunk: int = MAX_CONTEXT_CHARS_PER_CHUNK,
    max_total_chars: int = MAX_TOTAL_RAG_CONTEXT_CHARS,
) -> str:
    """Format retrieved LangChain Documents as numbered context blocks within a token budget."""
    if not docs:
        return "No relevant study material context was retrieved."

    blocks: list[str] = []
    used_chars = 0
    for index, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        source_name = meta.get("source") or "Unknown document"
        page = meta.get("page")
        chunk_id = meta.get("chunk_id", f"chunk-{index}")
        header = f"[Source {index}] {source_name}"
        if page is not None:
            header += f" (Page {page})"
        header += f" | Chunk: {chunk_id}"

        text = (doc.page_content or "").strip()
        if len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk].rstrip() + "..."
        block = f"{header}\n{text}"

        remaining = max_total_chars - used_chars
        if remaining <= 80:
            break
        if len(block) > remaining:
            block = block[:remaining].rstrip() + "..."
        blocks.append(block)
        used_chars += len(block)

    return "\n\n---\n\n".join(blocks)


def format_source_references(docs: Sequence[Document]) -> list[dict[str, Any]]:
    """Build structured source reference records strictly from retrieved chunk metadata."""
    references: list[dict[str, Any]] = []
    for index, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        references.append(
            {
                "source_id": index,
                "source_type": meta.get("source_type", "unknown"),
                "source_name": meta.get("source") or "Unknown document",
                "page": meta.get("page"),
                "chunk_id": meta.get("chunk_id", f"chunk-{index}"),
                "content": (doc.page_content or "").strip(),
            }
        )
    return references


def extract_cited_source_ids(answer_text: str, valid_source_ids: Sequence[int]) -> list[int]:
    """Extract [Source N] IDs cited by the LLM and intersect with retrieved IDs."""
    if not answer_text:
        return []
    valid_set = set(valid_source_ids)
    found: list[int] = []
    for match in _SOURCE_CITATION_PATTERN.findall(answer_text):
        source_num = int(match)
        if source_num in valid_set and source_num not in found:
            found.append(source_num)
    return sorted(found)


def format_chat_history(
    messages: Sequence[dict[str, Any]],
    max_turns: int = MAX_HISTORY_TURNS,
    max_msg_chars: int = MAX_HISTORY_MSG_CHARS,
) -> str:
    """Format a bounded window of recent chat messages for follow-up rewriting."""
    if not messages:
        return ""
    window = messages[-(max_turns * 2) :]
    lines: list[str] = []
    for msg in window:
        role = msg.get("role", "user").capitalize()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if len(content) > max_msg_chars:
            content = content[:max_msg_chars].rstrip() + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def compute_files_signature(uploaded_files: Sequence[Any], *extra_parts: Any) -> str:
    """Compute a deterministic SHA-256 signature to prevent duplicate processing."""
    hasher = hashlib.sha256()
    for part in extra_parts:
        hasher.update(f"{part}|".encode("utf-8"))
    for f in uploaded_files or []:
        if f is None:
            continue
        name = getattr(f, "name", "")
        size = getattr(f, "size", 0)
        raw = f.getvalue() if hasattr(f, "getvalue") else b""
        hasher.update(f"|{name}:{size}:".encode("utf-8"))
        hasher.update(raw)
    return hasher.hexdigest()


def compute_text_signature(*texts: Any) -> str:
    """Compute a deterministic SHA-256 signature for strings/settings."""
    hasher = hashlib.sha256()
    for item in texts:
        hasher.update(f"{item}|".encode("utf-8"))
    return hasher.hexdigest()


def roadmap_to_markdown(roadmap: Any) -> str:
    """Export a PreparationRoadmap Pydantic model to clean Markdown."""
    lines = [
        f"# PrepSync AI Preparation Roadmap — {roadmap.company_name or 'Target Company'} ({roadmap.job_role or 'Target Role'})",
        "",
        f"- **Available Time:** {roadmap.available_days} day(s) × {roadmap.hours_per_day:.1f} hrs/day = {roadmap.total_available_hours:.1f} hrs",
        f"- **Scheduled Time:** {roadmap.total_scheduled_hours:.1f} hrs",
        "",
    ]
    if roadmap.strategy_summary:
        lines.extend(["## Strategy Summary", roadmap.strategy_summary, ""])

    lines.append("## Day-Wise Schedule")
    lines.append("")
    for s in roadmap.sessions:
        lines.extend(
            [
                f"### Day {s.day}: {s.topic} ({s.priority} Priority · {s.duration_hours:.1f} hrs)",
                f"- **Objective:** {s.learning_objective}",
                f"- **Subtopics:** {', '.join(s.subtopics) if s.subtopics else 'Core concepts'}",
                f"- **Practice Activity:** {s.practice_activity}",
                f"- **Study Material:** {s.study_material_ref}",
                "",
            ]
        )

    if roadmap.deferred_topics:
        lines.extend(["## Deferred Topics (Insufficient Time)", ""])
        for topic in roadmap.deferred_topics:
            lines.append(f"- {topic}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def roadmap_to_csv(roadmap: Any) -> str:
    """Export a PreparationRoadmap Pydantic model to CSV text."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "Day",
            "Topic",
            "Priority",
            "Duration (hrs)",
            "Subtopics",
            "Learning Objective",
            "Practice Activity",
            "Study Material",
        ]
    )
    for s in roadmap.sessions:
        writer.writerow(
            [
                s.day,
                s.topic,
                s.priority,
                f"{s.duration_hours:.1f}",
                "; ".join(s.subtopics),
                s.learning_objective,
                s.practice_activity,
                s.study_material_ref,
            ]
        )
    return buffer.getvalue()


def questions_to_markdown(
    question_set: Sequence[Any],
    company_name: str = "",
    job_role: str = "",
) -> str:
    """Export generated interview questions and suggested answers as Markdown."""
    header = "# PrepSync AI — Interview Questions"
    if company_name or job_role:
        header += f" ({company_name} — {job_role})"
    lines = [header, ""]

    for idx, q in enumerate(question_set, start=1):
        lines.extend(
            [
                f"## Q{idx}. {q.question}",
                f"- **Category:** {q.category} | **Difficulty:** {q.difficulty} | **Topic:** {q.topic}",
                f"- **Label:** {q.evidence_type}",
                f"- **Why it matters:** {q.relevance}",
                "",
                "**Suggested Answer:**",
                q.suggested_answer,
                "",
            ]
        )
        if q.key_points:
            lines.append("**Key Points:**")
            for pt in q.key_points:
                lines.append(f"- {pt}")
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def build_answer_markdown_export(
    question: str,
    answer: str,
    sources: Sequence[dict[str, Any]],
    cited_ids: Sequence[int],
    general_note: str = "",
    response_time: float | None = None,
) -> str:
    """Generate a downloadable Markdown file for the latest AI Study Assistant response."""
    lines = [
        "# PrepSync AI — Study Assistant Answer",
        "",
        "## Question",
        question.strip(),
        "",
        "## Document-Grounded Answer",
        answer.strip(),
        "",
    ]
    if general_note:
        lines.extend(
            [
                "## General Knowledge Supplement (Not From Uploaded Notes)",
                general_note.strip(),
                "",
            ]
        )
    if response_time is not None:
        lines.append(f"*Generation time: {response_time:.2f}s | Retrieved chunks: {len(sources)}*")
        lines.append("")

    if sources:
        cited_set = set(cited_ids)
        lines.append("## Retrieved Study Material Sources")
        lines.append("")
        for ref in sources:
            tag = " (Cited by model)" if ref["source_id"] in cited_set else " (Retrieved)"
            page_info = f", Page {ref['page']}" if ref.get("page") is not None else ""
            lines.append(f"### Source {ref['source_id']}: {ref['source_name']}{page_info}{tag}")
            lines.append(f"- Chunk ID: `{ref['chunk_id']}`")
            lines.append("")
            lines.append(ref["content"])
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def get_friendly_error_message(error: Exception) -> str:
    """Convert raw exceptions into safe, actionable user messages without leaking secrets."""
    raw = str(error)
    lower = raw.lower()

    if "api_key_invalid" in lower or "api key not valid" in lower or "invalid api key" in lower:
        return "Invalid Gemini API key. Check GOOGLE_API_KEY in your .env file and restart the app."
    if "quota" in lower or "resource_exhausted" in lower or "429" in lower or "rate limit" in lower:
        return "Gemini API quota or rate limit exceeded. Wait briefly or check your Google AI Studio usage."
    if "permission_denied" in lower or "403" in lower:
        return "Access denied by the Gemini API. Confirm your API key has access to the configured model."
    if ("not_found" in lower or "404" in lower) and "model" in lower:
        return (
            "The configured GEMINI_MODEL was not found or is unsupported. "
            "Update GEMINI_MODEL in .env to an active model (e.g., gemini-3.5-flash)."
        )
    if "missing" in lower and "api key" in lower:
        return "Google Gemini API key is missing. Copy .env.example to .env and set GOOGLE_API_KEY."
    if "validation" in lower or "structured" in lower or "json" in lower:
        return "The AI returned an unexpected response format. Please retry the operation."
    if "deadline_exceeded" in lower or "504" in lower:
        return (
            "The Gemini API timed out (504 Deadline Exceeded). Please retry, or switch "
            "GEMINI_MODEL in your .env file to `gemini-3.5-flash-lite` for faster responses."
        )
    if "unavailable" in lower or "503" in lower or "high demand" in lower or "overloaded" in lower:
        return (
            "The configured Gemini model is temporarily experiencing high demand (503 Unavailable). "
            "Wait a few seconds and retry, or set GEMINI_MODEL=gemini-3.5-flash-lite in .env."
        )
    if "timeout" in lower or "timed out" in lower:
        return "The request timed out. Check your internet connection and try again."
    if "connection" in lower or "dns" in lower or "network" in lower or "failed to establish" in lower:
        return "Network error while contacting an external service. Check your connection and retry."
    if isinstance(error, (ValueError, RuntimeError)):
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        safe = raw.replace(api_key, "[REDACTED]") if api_key else raw
        return safe

    return "An unexpected error occurred. Please check your inputs and configuration, then retry."
