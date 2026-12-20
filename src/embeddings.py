"""Embedding model initialization using Hugging Face sentence-transformers.

Why embeddings are required:
Computers cannot directly compare the *meaning* of two sentences using raw text.
An embedding model converts each chunk of text into a dense numerical vector
(for all-MiniLM-L6-v2, a 384-dimensional vector) that captures semantic meaning.

How embeddings support semantic similarity search:
Sentences with similar meanings produce vectors that point in similar directions
in vector space — even when they use different words (for example, "container
image" vs "Docker build artifact"). FAISS compares the query vector against
stored chunk vectors to quickly retrieve the most semantically relevant passages.
"""

from __future__ import annotations

from typing import Any

from config import EMBEDDING_MODEL_NAME


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> Any:
    """Initialize and return a local HuggingFaceEmbeddings model running on CPU.

    Running embeddings locally avoids paying for a separate embedding API.
    In app.py, this call is wrapped with @st.cache_resource so the model is
    loaded once per server process instead of on every Streamlit rerun.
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
            # Normalizing vectors to unit length makes L2 distance equivalent to cosine similarity.
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load embedding model '{model_name}'. Ensure sentence-transformers "
            "is installed and you have internet access for the first-time model download."
        ) from exc
