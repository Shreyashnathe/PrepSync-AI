"""Parallel structured extraction for student resumes and target job descriptions.

Demonstrates LangChain's `RunnableParallel` and `with_structured_output(PydanticModel)`.
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import Runnable, RunnableParallel

from config import MAX_PROFILE_TEXT_CHARS
from src.prompts import JD_EXTRACTION_PROMPT, RESUME_EXTRACTION_PROMPT
from src.schemas import JobDescriptionAnalysis, ResumeAnalysis
from src.utils import truncate_text


def _ensure_model(result: Any, model_cls: type[Any]) -> Any:
    """Validate structured output into the expected Pydantic model class."""
    if isinstance(result, model_cls):
        return result
    if isinstance(result, dict):
        return model_cls.model_validate(result)
    raise ValueError(f"Expected structured {model_cls.__name__} response from the model.")


def build_profile_analysis_chain(llm: Any) -> Runnable:
    """Build a RunnableParallel chain that analyzes resume and JD independently."""
    resume_chain = RESUME_EXTRACTION_PROMPT | llm.with_structured_output(ResumeAnalysis)
    jd_chain = JD_EXTRACTION_PROMPT | llm.with_structured_output(JobDescriptionAnalysis)

    return RunnableParallel(
        resume=resume_chain,
        jd=jd_chain,
    )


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
        }
    )

    resume_analysis: ResumeAnalysis = _ensure_model(output["resume"], ResumeAnalysis)
    jd_analysis: JobDescriptionAnalysis = _ensure_model(output["jd"], JobDescriptionAnalysis)

    # Ensure combined technical_skills always includes categorized skills (deduplicated).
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

    # Honor explicit user-entered company/role while falling back to JD-extracted values.
    if (company_name or "").strip():
        jd_analysis.company_name = company_name.strip()
    if (job_role or "").strip():
        jd_analysis.job_title = job_role.strip()

    return resume_analysis, jd_analysis


def summarize_profile_for_prompt(resume: ResumeAnalysis) -> str:
    """Create a compact factual summary of the resume for downstream RAG/question prompts."""
    parts: list[str] = []
    if resume.education:
        parts.append("Education: " + "; ".join(resume.education[:3]))
    if resume.technical_skills:
        parts.append("Skills: " + ", ".join(resume.technical_skills[:30]))
    if resume.projects:
        proj_lines = [
            f"- {p.name} ({', '.join(p.technologies) if p.technologies else 'tech not specified'}): {p.description}"
            for p in resume.projects[:6]
        ]
        parts.append("Projects:\n" + "\n".join(proj_lines))
    if resume.internships:
        parts.append("Internships:\n- " + "\n- ".join(resume.internships[:4]))
    if resume.work_experience:
        parts.append("Experience:\n- " + "\n- ".join(resume.work_experience[:4]))
    if resume.certifications:
        parts.append("Certifications: " + ", ".join(resume.certifications[:6]))
    return "\n".join(parts) if parts else "No structured resume details provided yet."


def summarize_jd_for_prompt(jd: JobDescriptionAnalysis) -> str:
    """Create a compact summary of the target job description for downstream prompts."""
    parts: list[str] = []
    if jd.company_name:
        parts.append(f"Company: {jd.company_name}")
    if jd.job_title:
        parts.append(f"Role: {jd.job_title}")
    if jd.required_skills:
        parts.append("Required skills: " + ", ".join(jd.required_skills[:25]))
    if jd.preferred_skills:
        parts.append("Preferred skills: " + ", ".join(jd.preferred_skills[:15]))
    if jd.responsibilities:
        parts.append("Key responsibilities:\n- " + "\n- ".join(jd.responsibilities[:6]))
    if jd.domain_knowledge:
        parts.append("Domain knowledge: " + ", ".join(jd.domain_knowledge[:12]))
    return "\n".join(parts) if parts else "No structured job description details provided yet."
