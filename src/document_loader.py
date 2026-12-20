"""Document ingestion for resumes, job descriptions, and study materials.

Reuses LangChain's PyPDFLoader and TextLoader with safe temp-file cleanup,
encoding fallback, file validation, and privacy-aware contact redaction.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from config import (
    JD_ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_MB,
    RESUME_ALLOWED_EXTENSIONS,
    STUDY_ALLOWED_EXTENSIONS,
)
from src.utils import redact_personal_contact_info, validate_uploaded_file


@dataclass
class LoadResult:
    """Structured result returned after loading multiple study material documents."""

    documents: list[Document] = field(default_factory=list)
    loaded_sources: list[str] = field(default_factory=list)
    total_pages: int = 0
    errors: list[str] = field(default_factory=list)


def _load_text_with_fallback(file_path: str) -> list[Document]:
    """Load TXT/Markdown files trying UTF-8 first and falling back to latin-1."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return TextLoader(file_path, encoding=encoding).load()
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode text file using UTF-8 or Latin-1 encoding.")


def load_local_file(file_path: str, original_name: str | None = None) -> tuple[list[Document], int]:
    """Load a single PDF, TXT, or Markdown file from disk and normalize metadata.

    Returns (documents, page_count). page_count is 0 for TXT/Markdown files.
    """
    display_name = original_name or Path(file_path).name
    extension = Path(display_name).suffix.lower()

    if extension == ".pdf":
        raw_docs = PyPDFLoader(file_path).load()
        if not raw_docs:
            raise ValueError(f"'{display_name}' contains no readable pages.")

        valid_docs: list[Document] = []
        for idx, doc in enumerate(raw_docs):
            text = (doc.page_content or "").strip()
            if not text:
                continue
            # PyPDFLoader uses 0-based page numbers; convert to 1-based for display.
            zero_based_page = doc.metadata.get("page", idx)
            page_num = int(zero_based_page) + 1 if isinstance(zero_based_page, int) else idx + 1
            doc.metadata = {
                "source": display_name,
                "source_type": "pdf",
                "source_url": None,
                "page": page_num,
            }
            valid_docs.append(doc)

        if not valid_docs:
            raise ValueError(
                f"No extractable text found in '{display_name}'. "
                "Scanned or image-only PDFs are not supported without OCR."
            )
        return valid_docs, len(raw_docs)

    if extension in {".txt", ".md"}:
        raw_docs = _load_text_with_fallback(file_path)
        valid_docs = []
        source_type = extension.lstrip(".")
        for doc in raw_docs:
            text = (doc.page_content or "").strip()
            if not text:
                continue
            doc.metadata = {
                "source": display_name,
                "source_type": source_type,
                "source_url": None,
                "page": None,
            }
            valid_docs.append(doc)

        if not valid_docs:
            raise ValueError(f"'{display_name}' does not contain any readable text.")
        return valid_docs, 0

    raise ValueError(f"Unsupported file extension '{extension}' for '{display_name}'.")


def load_uploaded_file(
    uploaded_file: Any,
    allowed_extensions: Sequence[str] = STUDY_ALLOWED_EXTENSIONS,
) -> tuple[list[Document], int]:
    """Write an uploaded file to a temp path, parse it, and immediately delete the temp file."""
    is_valid, err = validate_uploaded_file(
        uploaded_file,
        allowed_extensions=allowed_extensions,
        max_size_mb=MAX_FILE_SIZE_MB,
    )
    if not is_valid:
        raise ValueError(err)

    original_name = uploaded_file.name
    extension = Path(original_name).suffix.lower()
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as tmp:
            tmp.write(uploaded_file.getvalue())
            temp_path = tmp.name
        return load_local_file(temp_path, original_name=original_name)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def extract_resume_text(uploaded_file: Any, redact_pii: bool = True) -> str:
    """Extract clean text from a PDF or TXT resume and optionally redact contact info."""
    docs, _ = load_uploaded_file(uploaded_file, allowed_extensions=RESUME_ALLOWED_EXTENSIONS)
    combined = "\n\n".join(doc.page_content.strip() for doc in docs if doc.page_content.strip())
    if not combined:
        raise ValueError("The uploaded resume contains no extractable text.")
    return redact_personal_contact_info(combined) if redact_pii else combined


def extract_jd_text(uploaded_file: Any | None = None, pasted_text: str = "") -> str:
    """Extract job description text from an uploaded PDF/TXT/MD file or pasted text area."""
    if uploaded_file is not None:
        docs, _ = load_uploaded_file(uploaded_file, allowed_extensions=JD_ALLOWED_EXTENSIONS)
        combined = "\n\n".join(doc.page_content.strip() for doc in docs if doc.page_content.strip())
        if combined:
            return combined
        raise ValueError("The uploaded job description contains no extractable text.")

    cleaned = (pasted_text or "").strip()
    if not cleaned:
        raise ValueError("Please upload a job description file or paste the job description text.")
    return cleaned


def ingest_study_materials(uploaded_files: Sequence[Any] | None = None) -> LoadResult:
    """Load multiple PDF, TXT, or Markdown study notes while collecting per-file errors."""
    result = LoadResult()
    for uploaded_file in uploaded_files or []:
        try:
            docs, page_count = load_uploaded_file(
                uploaded_file,
                allowed_extensions=STUDY_ALLOWED_EXTENSIONS,
            )
            result.documents.extend(docs)
            result.total_pages += page_count
            result.loaded_sources.append(uploaded_file.name)
        except Exception as exc:
            result.errors.append(f"{getattr(uploaded_file, 'name', 'File')}: {exc}")
    return result
