"""FAISS vector store creation, incremental indexing, and deduplicated retrieval."""

from __future__ import annotations

import re
from typing import Any, Sequence

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from config import DEDUP_SIMILARITY_THRESHOLD, DEFAULT_TOP_K

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def create_vector_store(chunks: Sequence[Document], embeddings: Any) -> FAISS:
    """Build an in-memory FAISS index from document chunks and an embedding model."""
    if not chunks:
        raise ValueError("Cannot create a vector store from an empty list of document chunks.")
    if embeddings is None:
        raise ValueError("An initialized embedding model is required to build the vector store.")
    return FAISS.from_documents(list(chunks), embeddings)


def add_chunks_to_vector_store(
    vector_store: FAISS | None,
    new_chunks: Sequence[Document],
    embeddings: Any,
) -> FAISS:
    """Incrementally append newly processed chunks without rebuilding unchanged embeddings."""
    if not new_chunks:
        if vector_store is None:
            raise ValueError("Cannot create a vector store from an empty list of document chunks.")
        return vector_store
    if vector_store is None:
        return create_vector_store(new_chunks, embeddings)
    vector_store.add_documents(list(new_chunks))
    return vector_store


def _token_set(text: str) -> set[str]:
    return set(_TOKEN_PATTERN.findall((text or "").lower()))


def deduplicate_retrieved_chunks(
    docs: Sequence[Document],
    similarity_threshold: float = DEDUP_SIMILARITY_THRESHOLD,
) -> list[Document]:
    """Remove exact or heavily overlapping retrieved chunks to reduce prompt tokens."""
    selected: list[Document] = []
    seen_texts: set[str] = set()
    seen_tokens: list[set[str]] = []

    for doc in docs:
        normalized = " ".join((doc.page_content or "").lower().split())
        if not normalized or normalized in seen_texts:
            continue

        tokens = _token_set(normalized)
        is_near_dup = False
        if tokens:
            for existing in seen_tokens:
                union = len(tokens | existing)
                if union and (len(tokens & existing) / union) >= similarity_threshold:
                    is_near_dup = True
                    break
        if is_near_dup:
            continue

        seen_texts.add(normalized)
        seen_tokens.append(tokens)
        selected.append(doc)

    return selected


def get_retriever(
    vector_store: FAISS,
    top_k: int = DEFAULT_TOP_K,
) -> VectorStoreRetriever:
    """Return a LangChain retriever configured for semantic similarity search."""
    if vector_store is None:
        raise ValueError("No knowledge base is loaded. Please process documents first.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )


def retrieve_relevant_chunks(
    vector_store: FAISS,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    deduplicate: bool = True,
) -> list[Document]:
    """Retrieve top-k semantically similar chunks, filtering near-duplicates."""
    cleaned_query = (query or "").strip()
    if not cleaned_query or vector_store is None:
        return []

    # Oversample slightly only when deduplicating so we still return up to top_k unique chunks.
    fetch_k = top_k + 2 if deduplicate else top_k
    candidates = vector_store.similarity_search(cleaned_query, k=fetch_k)
    if deduplicate:
        return deduplicate_retrieved_chunks(candidates)[:top_k]
    return candidates[:top_k]
