"""Text chunking module using LangChain's RecursiveCharacterTextSplitter."""

from __future__ import annotations

from typing import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE


def split_documents(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into overlapping chunks while preserving source metadata.

    Why chunking is needed:
    1. LLMs have context window limits and perform worse on huge un-filtered inputs.
    2. Smaller, focused chunks produce sharper embeddings for semantic search.
    3. Overlap preserves sentences or ideas that sit across chunk boundaries.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    non_empty_docs = [
        doc for doc in documents if doc is not None and (doc.page_content or "").strip()
    ]
    if not non_empty_docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try larger structural breaks first (paragraphs -> lines -> words -> characters).
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
        add_start_index=True,
    )

    raw_chunks = splitter.split_documents(non_empty_docs)

    processed_chunks: list[Document] = []
    chunk_counter = 0
    for chunk in raw_chunks:
        text = (chunk.page_content or "").strip()
        if not text:
            continue

        chunk_counter += 1
        meta = dict(chunk.metadata or {})
        meta["chunk_id"] = f"chunk-{chunk_counter:04d}"
        meta["chunk_index"] = chunk_counter
        # Ensure consistent keys exist on every chunk for downstream source formatting.
        meta.setdefault("source", "Unknown source")
        meta.setdefault("source_type", "unknown")
        meta.setdefault("source_url", None)
        meta.setdefault("page", None)

        processed_chunks.append(Document(page_content=text, metadata=meta))

    return processed_chunks
