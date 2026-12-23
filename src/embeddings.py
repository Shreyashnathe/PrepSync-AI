"""Embedding model initialization using Hugging Face sentence-transformers.

Why embeddings are required:
Computers cannot directly compare the *meaning* of two sentences using raw text.
An embedding model converts each chunk into a dense 384-dimensional vector
capturing semantic meaning so FAISS can find conceptually similar passages.
"""

from __future__ import annotations

from typing import Any

from config import EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL_NAME


def load_embedding_model(
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> Any:
    """Initialize a cached CPU HuggingFaceEmbeddings model with batched encoding.

    Normalizing vectors to unit length makes L2 distance equivalent to cosine similarity.
    In app.py, this function is wrapped with @st.cache_resource so it runs only once
    per application process instead of on every Streamlit rerun.
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:
        raise RuntimeError(
            "Missing embedding dependency 'langchain-huggingface' or 'sentence-transformers'. "
            "Install requirements with: python -m pip install -r requirements.txt"
        ) from exc

    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": max(1, int(batch_size)),
            },
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load embedding model '{model_name}'. Ensure sentence-transformers "
            "is installed and you have internet access for the first-time model download."
        ) from exc
