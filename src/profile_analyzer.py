"""Parallel structured extraction for student resumes and target job descriptions.

Demonstrates LangChain's `RunnableParallel` and `with_structured_output(PydanticModel)`.
Uses one structured call per document instead of separate skill/project/experience calls.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.runnables import Runnable, RunnableParallel

from config import MAX_PARALLEL_LLM_CALLS, MAX_PROFILE_TEXT_CHARS
from src.prompts import JD_EXTRACTION_PROMPT, RESUME_EXTRACTION_PROMPT
from src.schemas import JobDescriptionAnalysis, ResumeAnalysis
from src.utils import truncate_text

_QUERY_WORD_PATTERN = re.compile(r"[a-z0-9#+.]{2,}")


def _ensure_model(result: Any, model_cls: type[Any]) -> Any:
    if isinstance(result, model_cls):
        return result
    if isinstance(result, dict):
        return model_cls.model_validate(result)
    raise ValueError(f"Expected structured {model_cls.__name__} response from the model.")


def build_profile_analysis_chain(llm: Any) -> Runnable:
    """Build a bounded RunnableParallel chain analyzing resume and JD concurrently."""
    resume_chain = RESUME_EXTRACTION_PROMPT | llm.with_structured_output(ResumeAnalysis)
    jd_chain = JD_EXTRACTION_PROMPT | llm.with_structured_output(JobDescriptionAnalysis)
    return RunnableParallel(resume=resume_chain, jd=jd_chain)


def analyze_resume_and_jd(
    resume_text: str,
    jd_text: str,
    llm: Any,
    company_name: str = "",
    job_role: str = "",
) -> tuple[ResumeAnalysis, JobDescriptionAnalysis]:
    """Run independent Resume and JD structured extraction chains in parallel."""
    cleaned_resume = truncate_text(resume_text, MAX_PROFILE_TEXT_CHARS)
    cleaned_jd = truncate_text(jd_text, MAX_PROFILE_TEXT_CHARS)
    if not cleaned_resume:
        raise ValueError("Resume text is empty. Upload a readable PDF or TXT resume.")
    if not cleaned_jd:
        raise ValueError("Job description text is empty. Upload a file or paste the JD.")

    chain = build_profile_analysis_chain(llm)
    output = chain.invoke(
        {
            "resume_text": cleaned_resume,
            "jd_text": cleaned_jd,
            "company_name": (company_name or "").strip() or "Not specified",
            "job_role": (job_role or "").strip() or "Not specified",
        },
        config={"max_concurrency": min(2, MAX_PARALLEL_LLM_CALLS)},
    )

    resume_analysis: ResumeAnalysis = _ensure_model(output["resume"], ResumeAnalysis)
    jd_analysis: JobDescriptionAnalysis = _ensure_model(output["jd"], JobDescriptionAnalysis)

    # Deduplicate combined skills deterministically in Python.
    combined: list[str] = []
    seen: set[str] = set()
    for skill in (
        list(resume_analysis.technical_skills)
        + list(resume_analysis.programming_languages)
        + list(resume_analysis.frameworks_and_libraries)
        + list(resume_analysis.databases)
        + list(resume_analysis.tools_and_technologies)
    ):
        clean_skill = skill.strip()
        if clean_skill and clean_skill.lower() not in seen:
            combined.append(clean_skill)
            seen.add(clean_skill.lower())
    resume_analysis.technical_skills = combined

    if (company_name or "").strip():
        jd_analysis.company_name = company_name.strip()
    if (job_role or "").strip():
        jd_analysis.job_title = job_role.strip()

    return resume_analysis, jd_analysis


def _prioritize_by_query(items: list[str], query: str, limit: int) -> list[str]:
    """Keep query-matching items first so compact RAG prompts stay relevant."""
    if not query or len(items) <= limit:
        return items[:limit]
    q_words = set(_QUERY_WORD_PATTERN.findall(query.lower()))
    if not q_words:
        return items[:limit]
    scored = sorted(
        items,
        key=lambda item: sum(1 for w in q_words if w in item.lower()),
        reverse=True,
    )
    return scored[:limit]


def summarize_profile_for_prompt(resume: ResumeAnalysis, query: str = "") -> str:
    """Create a tight factual resume slice for RAG prompts (avoids token bloat)."""
    parts: list[str] = []
    if resume.technical_skills:
        skills = _prioritize_by_query(resume.technical_skills, query, limit=15)
        parts.append("Skills: " + ", ".join(skills))
    if resume.projects:
        proj_texts = [
            f"{p.name} ({', '.join(p.technologies[:5])})" if p.technologies else p.name
            for p in resume.projects
        ]
        parts.append("Projects: " + "; ".join(_prioritize_by_query(proj_texts, query, limit=3)))
    if resume.internships:
        parts.append("Internships: " + "; ".join(resume.internships[:2]))
    return "\n".join(parts) if parts else "Not provided."


def summarize_jd_for_prompt(jd: JobDescriptionAnalysis, query: str = "") -> str:
    """Create a tight summary of target JD requirements for RAG prompts."""
    parts: list[str] = []
    if jd.required_skills:
        req = _prioritize_by_query(jd.required_skills, query, limit=12)
        parts.append("Required: " + ", ".join(req))
    if jd.preferred_skills:
        pref = _prioritize_by_query(jd.preferred_skills, query, limit=6)
        parts.append("Preferred: " + ", ".join(pref))
    if jd.responsibilities:
        resp = _prioritize_by_query(jd.responsibilities, query, limit=3)
        parts.append("Responsibilities: " + "; ".join(resp))
    return "\n".join(parts) if parts else "Not provided."
