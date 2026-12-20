"""Personalized RAG study assistant pipeline built with LangChain LCEL.

Reuses the existing DocuDev AI LLM initialization, FAISS retrieval, follow-up
query rewriting, and metadata-backed source formatting — extended with target
company/role context, resume/JD personalization, explanation modes, and an
opt-in separately labeled general-knowledge fallback.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

from config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    INSUFFICIENT_INFO_MESSAGE,
    MAX_HISTORY_TURNS,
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

# Heuristic for detecting short or pronoun-heavy follow-up questions.
_FOLLOW_UP_PATTERN = re.compile(
    r"\b(it|its|that|this|these|those|they|them|their|above|previous|same|more|also|elaborate|another|example)\b",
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
    standalone_query: str = ""
    explanation_mode: str = "Interview-ready answer"
    used_general_knowledge: bool = False


def get_llm(
    api_key: str | None = None,
    model_name: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatGoogleGenerativeAI:
    """Initialize Google Gemini via langchain-google-genai."""
    resolved_key = (api_key if api_key is not None else get_google_api_key()).strip()
    if not is_valid_api_key(resolved_key):
        raise ValueError(
            "Google Gemini API key is missing or still set to a placeholder. "
            "Copy .env.example to .env and set GOOGLE_API_KEY."
        )
    resolved_model = (model_name or get_gemini_model() or DEFAULT_GEMINI_MODEL).strip()
    return ChatGoogleGenerativeAI(
        model=resolved_model,
        google_api_key=resolved_key,
        temperature=temperature,
    )


def needs_query_rewrite(question: str, chat_history: Sequence[dict[str, Any]]) -> bool:
    """Return True only when rewriting a follow-up question is likely helpful."""
    if not chat_history:
        return False
    cleaned = (question or "").strip()
    words = cleaned.split()
    if not words:
        return False
    return len(words) <= 6 or bool(_FOLLOW_UP_PATTERN.search(cleaned))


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
    """Compose a classic LCEL RAG chain connecting retriever, prompt, LLM, and parser."""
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
    """Generate a separate general-knowledge note with ZERO document citations."""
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
    """Execute the full personalized RAG study pipeline with optional general-knowledge fallback."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Please enter a study question.")

    start_time = time.perf_counter()

    # Conditional route: if no study-notes vector store exists yet, only answer if
    # the student explicitly opted into general-knowledge mode.
    if vector_store is None:
        if not allow_general_knowledge:
            raise ValueError(
                "No study materials are indexed yet. Upload study notes in the sidebar "
                "or enable 'Allow general-knowledge supplement'."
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
            standalone_query=cleaned_question,
            explanation_mode=explanation_mode,
            used_general_knowledge=True,
        )

    # Step 1: Rewrite ambiguous follow-up questions using bounded recent history.
    standalone_query = cleaned_question
    if chat_history and needs_query_rewrite(cleaned_question, chat_history):
        try:
            standalone_query = rewrite_follow_up_question(
                cleaned_question, chat_history, llm, job_role=job_role
            )
        except Exception:
            standalone_query = cleaned_question

    # Step 2: Embed the query and retrieve top-k relevant study material chunks from FAISS.
    retrieved_docs: list[Document] = retrieve_relevant_chunks(
        vector_store, query=standalone_query, top_k=top_k
    )

    if not retrieved_docs:
        general_note = ""
        if allow_general_knowledge:
            general_note = _generate_general_supplement(
                cleaned_question, llm, explanation_mode, company_name, job_role
            )
        return RAGResponse(
            answer=INSUFFICIENT_INFO_MESSAGE,
            general_knowledge_note=general_note,
            sources=[],
            cited_source_ids=[],
            retrieved_count=0,
            response_time=time.perf_counter() - start_time,
            standalone_query=standalone_query,
            explanation_mode=explanation_mode,
            used_general_knowledge=bool(general_note),
        )

    # Step 3: Run LCEL prompt -> Gemini -> StrOutputParser over the exact retrieved chunks.
    mode_instruction = EXPLANATION_MODE_INSTRUCTIONS.get(
        explanation_mode,
        EXPLANATION_MODE_INSTRUCTIONS["Interview-ready answer"],
    )
    context_text = format_docs_for_context(retrieved_docs)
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

    # Step 4: Build verifiable metadata-backed source references (never LLM-invented).
    sources = format_source_references(retrieved_docs)
    valid_ids = [ref["source_id"] for ref in sources]
    cited_ids = extract_cited_source_ids(answer, valid_ids)

    # Step 5: Optional separately labeled general-knowledge supplement when notes fall short.
    general_note = ""
    insufficient = INSUFFICIENT_INFO_MESSAGE.lower() in answer.lower()
    if allow_general_knowledge and insufficient:
        general_note = _generate_general_supplement(
            cleaned_question, llm, explanation_mode, company_name, job_role
        )

    return RAGResponse(
        answer=answer,
        general_knowledge_note=general_note,
        sources=sources,
        cited_source_ids=cited_ids,
        retrieved_count=len(retrieved_docs),
        response_time=time.perf_counter() - start_time,
        standalone_query=standalone_query,
        explanation_mode=explanation_mode,
        used_general_knowledge=bool(general_note),
    )
