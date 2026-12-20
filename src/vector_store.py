"""FAISS vector store creation and semantic similarity retrieval."""

from __future__ import annotations

from typing import Any, Sequence

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from config import DEFAULT_TOP_K


def create_vector_store(chunks: Sequence[Document], embeddings: Any) -> FAISS:
    """Build an in-memory FAISS index from document chunks and an embedding model."""
    if not chunks:
        raise ValueError("Cannot create a vector store from an empty list of document chunks.")
    if embeddings is None:
        raise ValueError("An initialized embedding model is required to build the vector store.")

    return FAISS.from_documents(list(chunks), embeddings)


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
) -> list[Document]:
    """Retrieve the top-k semantically similar document chunks for a query."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []
    retriever = get_retriever(vector_store, top_k=top_k)
    return retriever.invoke(cleaned_query)
