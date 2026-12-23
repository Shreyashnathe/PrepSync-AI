"""Optimized personalized RAG study assistant with streaming & smart query rewriting.

Key performance improvements:
- Reusable LLM client configuration with timeout, bounded retries, and task token caps.
- Fixed false-positive query rewriting: standalone short questions (e.g., "What is Docker?")
  skip rewriting and execute in 1 single LLM call instead of 2.
- Deduplicated FAISS retrieval + total RAG context character cap.
- Native token streaming (`stream_study_answer`) reporting real Time To First Token (TTFT).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Generator, Sequence

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

from config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    FALLBACK_GEMINI_MODELS,
    INSUFFICIENT_INFO_MESSAGE,
    LLM_MAX_RETRIES,
    LLM_TIMEOUT_SECONDS,
    MAX_HISTORY_TURNS,
    MAX_TOKENS_RAG,
    MAX_TOTAL_RAG_CONTEXT_CHARS,
    get_gemini_model,
    get_google_api_key,
)
from src.prompts import (
    EXPLANATION_MODE_INSTRUCTIONS,
    GENERAL_KNOWLEDGE_SUPPLEMENT_PROMPT,
    QUESTION_REWRITE_PROMPT,
    RAG_STUDY_PROMPT,
)
from src.utils import (
    extract_cited_source_ids,
    format_chat_history,
    format_docs_for_context,
    format_source_references,
    is_valid_api_key,
)
from src.vector_store import retrieve_relevant_chunks

# Only match genuine unresolved back-references/pronouns — NOT standalone words like "example".
_BACKREF_PATTERN = re.compile(
    r"\b(it|its|that|this|these|those|they|them|their|above|previous|former|latter|same|elaborate|clarify)\b",
    re.IGNORECASE,
)
_CONTINUATION_PREFIX = re.compile(
    r"^(and |also |why\b|how so\b|what about\b|how about\b|give (me )?(an |another )?example|more on\b|tell me more|explain more|compare them)",
    re.IGNORECASE,
)


@dataclass
class RAGResponse:
    """Structured result returned by the personalized RAG study assistant."""

    answer: str
    general_knowledge_note: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    cited_source_ids: list[int] = field(default_factory=list)
    retrieved_count: int = 0
    response_time: float = 0.0
    retrieval_time_ms: float = 0.0
    ttft_ms: float | None = None
    llm_calls: int = 0
    standalone_query: str = ""
    explanation_mode: str = "Interview-ready answer"
    used_general_knowledge: bool = False


def get_candidate_models(primary_model: str | None = None) -> list[str]:
    """Return deduplicated ordered model list: configured primary, then healthy fallbacks."""
    ordered: list[str] = []
    for candidate in (primary_model or get_gemini_model(), *FALLBACK_GEMINI_MODELS):
        name = (candidate or "").strip()
        if name and name not in ordered:
            ordered.append(name)
    return ordered


def is_transient_model_error(error: Exception) -> bool:
    """Return True only for temporary load/timeout errors eligible for fallback."""
    text = str(error).lower()
    if any(perm in text for perm in ("api_key_invalid", "invalid api key", "permission_denied", "403", "401")):
        return False
    return any(
        token in text
        for token in ("503", "504", "unavailable", "deadline_exceeded", "high demand", "overloaded")
    )


def call_with_model_fallback(
    operation: Any,
    llm_factory: Any,
    primary_model: str | None = None,
) -> tuple[Any, str]:
    """Execute an LLM operation with automatic fallback across backup models on 503/504 spikes.

    Permanent errors (e.g., invalid API key) fail immediately without retrying.
    """
    candidates = get_candidate_models(primary_model)
    last_error: Exception | None = None
    for idx, model_name in enumerate(candidates):
        try:
            llm = llm_factory(model_name)
            return operation(llm), model_name
        except Exception as exc:
            last_error = exc
            has_next = idx < len(candidates) - 1
            if not has_next or not is_transient_model_error(exc):
                raise
    assert last_error is not None
    raise last_error


def get_llm(
    api_key: str | None = None,
    model_name: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_output_tokens: int | None = None,
    streaming: bool = False,
) -> ChatGoogleGenerativeAI:
    """Initialize Google Gemini with timeout, limited retries, and optional token cap."""
    resolved_key = (api_key if api_key is not None else get_google_api_key()).strip()
    if not is_valid_api_key(resolved_key):
        raise ValueError(
            "Google Gemini API key is missing or still set to a placeholder. "
            "Copy .env.example to .env and set GOOGLE_API_KEY."
        )
    resolved_model = (model_name or get_gemini_model() or DEFAULT_GEMINI_MODEL).strip()
    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "google_api_key": resolved_key,
        "temperature": temperature,
        "timeout": LLM_TIMEOUT_SECONDS,
        "max_retries": LLM_MAX_RETRIES,
        "streaming": streaming,
    }
    if max_output_tokens is not None:
        kwargs["max_output_tokens"] = int(max_output_tokens)
    return ChatGoogleGenerativeAI(**kwargs)


def needs_query_rewrite(question: str, chat_history: Sequence[dict[str, Any]]) -> bool:
    """Return True ONLY when a follow-up genuinely references earlier turns.

    Standalone short questions like "What is Docker?" or "Explain Redis" return False,
    eliminating an unnecessary extra LLM round-trip on turn 2+.
    """
    if not chat_history:
        return False
    cleaned = (question or "").strip()
    if not cleaned:
        return False
    return bool(_BACKREF_PATTERN.search(cleaned) or _CONTINUATION_PREFIX.search(cleaned))


def rewrite_follow_up_question(
    question: str,
    chat_history: Sequence[dict[str, Any]],
    llm: Any,
    job_role: str = "",
    max_turns: int = MAX_HISTORY_TURNS,
) -> str:
    """Rewrite an ambiguous follow-up into a standalone search query."""
    history_text = format_chat_history(chat_history, max_turns=max_turns)
    if not history_text:
        return question.strip()

    rewrite_chain: Runnable = QUESTION_REWRITE_PROMPT | llm | StrOutputParser()
    rewritten = rewrite_chain.invoke(
        {
            "job_role": job_role or "Software Engineering role",
            "chat_history": history_text,
            "question": question.strip(),
        }
    )
    first_line = (rewritten or "").strip().splitlines()[0].strip() if rewritten else ""
    return first_line or question.strip()


def build_rag_chain(
    retriever: Any,
    llm: Any,
    explanation_mode: str = "Interview-ready answer",
    company_name: str = "",
    job_role: str = "",
    profile_summary: str = "",
    jd_summary: str = "",
) -> Runnable:
    """Compose a standard LCEL RAG chain connecting retriever, prompt, LLM, and parser."""
    mode_instruction = EXPLANATION_MODE_INSTRUCTIONS.get(
        explanation_mode,
        EXPLANATION_MODE_INSTRUCTIONS["Interview-ready answer"],
    )
    return (
        {
            "context": retriever | RunnableLambda(format_docs_for_context),
            "question": RunnablePassthrough(),
            "mode_instruction": RunnableLambda(lambda _: mode_instruction),
            "company_name": RunnableLambda(lambda _: company_name or "Not specified"),
            "job_role": RunnableLambda(lambda _: job_role or "Not specified"),
            "profile_summary": RunnableLambda(lambda _: profile_summary or "Not provided"),
            "jd_summary": RunnableLambda(lambda _: jd_summary or "Not provided"),
        }
        | RAG_STUDY_PROMPT
        | llm
        | StrOutputParser()
    )


def _generate_general_supplement(
    question: str,
    llm: Any,
    explanation_mode: str,
    company_name: str,
    job_role: str,
) -> str:
    mode_instruction = EXPLANATION_MODE_INSTRUCTIONS.get(
        explanation_mode,
        EXPLANATION_MODE_INSTRUCTIONS["Interview-ready answer"],
    )
    chain: Runnable = GENERAL_KNOWLEDGE_SUPPLEMENT_PROMPT | llm | StrOutputParser()
    return (
        chain.invoke(
            {
                "question": question,
                "mode_instruction": mode_instruction,
                "company_name": company_name or "Not specified",
                "job_role": job_role or "Not specified",
            }
        )
        or ""
    ).strip()


def _prepare_rag_context(
    question: str,
    vector_store: Any,
    llm: Any,
    top_k: int,
    chat_history: Sequence[dict[str, Any]] | None,
    job_role: str,
) -> tuple[str, list[Document], float, int]:
    """Run conditional rewrite + deduplicated FAISS retrieval; return (query, docs, ret_ms, llm_calls)."""
    standalone_query = question
    llm_calls = 0
    if chat_history and needs_query_rewrite(question, chat_history):
        try:
            standalone_query = rewrite_follow_up_question(
                question, chat_history, llm, job_role=job_role
            )
            llm_calls += 1
        except Exception:
            standalone_query = question

    t_ret = time.perf_counter()
    retrieved_docs = retrieve_relevant_chunks(vector_store, query=standalone_query, top_k=top_k)
    retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
    return standalone_query, retrieved_docs, retrieval_ms, llm_calls


def stream_study_answer(
    question: str,
    vector_store: Any,
    llm: Any,
    top_k: int = DEFAULT_TOP_K,
    chat_history: Sequence[dict[str, Any]] | None = None,
    explanation_mode: str = "Interview-ready answer",
    company_name: str = "",
    job_role: str = "",
    profile_summary: str = "",
    jd_summary: str = "",
    allow_general_knowledge: bool = False,
) -> tuple[Generator[str, None, None], dict[str, Any]]:
    """Stream a grounded RAG answer token-by-token and populate metadata dict on completion."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a study question.")

    start_time = time.perf_counter()
    mode_instruction = EXPLANATION_MODE_INSTRUCTIONS.get(
        explanation_mode,
        EXPLANATION_MODE_INSTRUCTIONS["Interview-ready answer"],
    )
    meta: dict[str, Any] = {
        "answer": "",
        "general_knowledge_note": "",
        "sources": [],
        "cited_source_ids": [],
        "retrieved_count": 0,
        "retrieval_time_ms": 0.0,
        "response_time": 0.0,
        "ttft_ms": None,
        "llm_calls": 0,
        "standalone_query": cleaned_question,
        "explanation_mode": explanation_mode,
        "used_general_knowledge": False,
    }

    if vector_store is None:
        if not allow_general_knowledge:
            raise ValueError(
                "No study materials are indexed yet. Upload study notes or enable "
                "'Allow general-knowledge supplement'."
            )
        meta["answer"] = INSUFFICIENT_INFO_MESSAGE
        meta["used_general_knowledge"] = True
        meta["llm_calls"] = 1

        def _gen_only() -> Generator[str, None, None]:
            chain: Runnable = GENERAL_KNOWLEDGE_SUPPLEMENT_PROMPT | llm | StrOutputParser()
            buf: list[str] = []
            for piece in chain.stream(
                {
                    "question": cleaned_question,
                    "mode_instruction": mode_instruction,
                    "company_name": company_name or "Not specified",
                    "job_role": job_role or "Not specified",
                }
            ):
                if piece:
                    if meta["ttft_ms"] is None:
                        meta["ttft_ms"] = (time.perf_counter() - start_time) * 1000.0
                    buf.append(piece)
                    yield piece
            meta["general_knowledge_note"] = "".join(buf).strip()
            meta["response_time"] = time.perf_counter() - start_time

        return _gen_only(), meta

    standalone_query, retrieved_docs, retrieval_ms, calls = _prepare_rag_context(
        cleaned_question, vector_store, llm, top_k, chat_history, job_role
    )
    meta["standalone_query"] = standalone_query
    meta["retrieval_time_ms"] = retrieval_ms
    meta["llm_calls"] = calls

    if not retrieved_docs:
        meta["answer"] = INSUFFICIENT_INFO_MESSAGE
        if allow_general_knowledge:
            meta["general_knowledge_note"] = _generate_general_supplement(
                cleaned_question, llm, explanation_mode, company_name, job_role
            )
            meta["used_general_knowledge"] = True
            meta["llm_calls"] += 1
        meta["response_time"] = time.perf_counter() - start_time

        def _empty_stream() -> Generator[str, None, None]:
            yield INSUFFICIENT_INFO_MESSAGE

        return _empty_stream(), meta

    context_text = format_docs_for_context(retrieved_docs, max_total_chars=MAX_TOTAL_RAG_CONTEXT_CHARS)
    sources = format_source_references(retrieved_docs)
    valid_ids = [ref["source_id"] for ref in sources]
    meta["sources"] = sources
    meta["retrieved_count"] = len(retrieved_docs)
    meta["llm_calls"] += 1

    def _token_generator() -> Generator[str, None, None]:
        chain: Runnable = RAG_STUDY_PROMPT | llm | StrOutputParser()
        buf: list[str] = []
        payload = {
            "context": context_text,
            "question": cleaned_question,
            "mode_instruction": mode_instruction,
            "company_name": company_name or "Not specified",
            "job_role": job_role or "Not specified",
            "profile_summary": profile_summary or "Not provided",
            "jd_summary": jd_summary or "Not provided",
        }
        for piece in chain.stream(payload):
            if piece:
                if meta["ttft_ms"] is None:
                    meta["ttft_ms"] = (time.perf_counter() - start_time) * 1000.0
                buf.append(piece)
                yield piece

        full_text = "".join(buf).strip() or INSUFFICIENT_INFO_MESSAGE
        meta["answer"] = full_text
        meta["cited_source_ids"] = extract_cited_source_ids(full_text, valid_ids)

        if allow_general_knowledge and INSUFFICIENT_INFO_MESSAGE.lower() in full_text.lower():
            meta["general_knowledge_note"] = _generate_general_supplement(
                cleaned_question, llm, explanation_mode, company_name, job_role
            )
            meta["used_general_knowledge"] = bool(meta["general_knowledge_note"])
            meta["llm_calls"] += 1

        meta["response_time"] = time.perf_counter() - start_time

    return _token_generator(), meta


def answer_study_question(
    question: str,
    vector_store: Any,
    llm: Any,
    top_k: int = DEFAULT_TOP_K,
    chat_history: Sequence[dict[str, Any]] | None = None,
    explanation_mode: str = "Interview-ready answer",
    company_name: str = "",
    job_role: str = "",
    profile_summary: str = "",
    jd_summary: str = "",
    allow_general_knowledge: bool = False,
) -> RAGResponse:
    """Execute the complete non-streaming RAG pipeline (used by tests & callers)."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a study question.")

    start_time = time.perf_counter()

    if vector_store is None:
        if not allow_general_knowledge:
            raise ValueError(
                "No study materials are indexed yet. Upload study notes or enable "
                "'Allow general-knowledge supplement'."
            )
        general_text = _generate_general_supplement(
            cleaned_question, llm, explanation_mode, company_name, job_role
        )
        return RAGResponse(
            answer=INSUFFICIENT_INFO_MESSAGE,
            general_knowledge_note=general_text,
            sources=[],
            cited_source_ids=[],
            retrieved_count=0,
            response_time=time.perf_counter() - start_time,
            llm_calls=1,
            standalone_query=cleaned_question,
            explanation_mode=explanation_mode,
            used_general_knowledge=True,
        )

    standalone_query, retrieved_docs, retrieval_ms, calls = _prepare_rag_context(
        cleaned_question, vector_store, llm, top_k, chat_history, job_role
    )

    if not retrieved_docs:
        general_note = ""
        if allow_general_knowledge:
            general_note = _generate_general_supplement(
                cleaned_question, llm, explanation_mode, company_name, job_role
            )
            calls += 1
        return RAGResponse(
            answer=INSUFFICIENT_INFO_MESSAGE,
            general_knowledge_note=general_note,
            sources=[],
            cited_source_ids=[],
            retrieved_count=0,
            response_time=time.perf_counter() - start_time,
            retrieval_time_ms=retrieval_ms,
            llm_calls=calls,
            standalone_query=standalone_query,
            explanation_mode=explanation_mode,
            used_general_knowledge=bool(general_note),
        )

    mode_instruction = EXPLANATION_MODE_INSTRUCTIONS.get(
        explanation_mode,
        EXPLANATION_MODE_INSTRUCTIONS["Interview-ready answer"],
    )
    context_text = format_docs_for_context(retrieved_docs, max_total_chars=MAX_TOTAL_RAG_CONTEXT_CHARS)
    generation_chain: Runnable = RAG_STUDY_PROMPT | llm | StrOutputParser()
    answer = (
        generation_chain.invoke(
            {
                "context": context_text,
                "question": cleaned_question,
                "mode_instruction": mode_instruction,
                "company_name": company_name or "Not specified",
                "job_role": job_role or "Not specified",
                "profile_summary": profile_summary or "Not provided",
                "jd_summary": jd_summary or "Not provided",
            }
        )
        or ""
    ).strip() or INSUFFICIENT_INFO_MESSAGE
    calls += 1

    sources = format_source_references(retrieved_docs)
    valid_ids = [ref["source_id"] for ref in sources]
    cited_ids = extract_cited_source_ids(answer, valid_ids)

    general_note = ""
    if allow_general_knowledge and INSUFFICIENT_INFO_MESSAGE.lower() in answer.lower():
        general_note = _generate_general_supplement(
            cleaned_question, llm, explanation_mode, company_name, job_role
        )
        calls += 1

    return RAGResponse(
        answer=answer,
        general_knowledge_note=general_note,
        sources=sources,
        cited_source_ids=cited_ids,
        retrieved_count=len(retrieved_docs),
        response_time=time.perf_counter() - start_time,
        retrieval_time_ms=retrieval_ms,
        llm_calls=calls,
        standalone_query=standalone_query,
        explanation_mode=explanation_mode,
        used_general_knowledge=bool(general_note),
    )
