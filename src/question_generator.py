"""Optimized interview question generator & lightweight text mock interview.

Key performance improvements:
- Removes redundant unused RunnableParallel construction.
- For small multi-category sets (<= 6 questions), uses 1 single structured LLM call
  instead of 2-3 separate API round-trips (cutting latency & rate-limit pressure).
- For larger multi-category sets (> 6 questions), runs clean bounded RunnableParallel.
"""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.runnables import RunnableParallel

from config import MAX_PARALLEL_LLM_CALLS
from src.prompts import (
    BALANCED_QUESTIONS_PROMPT,
    HR_BEHAVIORAL_QUESTIONS_PROMPT,
    MOCK_EVALUATION_PROMPT,
    MOCK_QUESTION_PROMPT,
    PROJECT_RESUME_QUESTIONS_PROMPT,
    TECHNICAL_QUESTIONS_PROMPT,
)
from src.schemas import (
    InterviewQuestion,
    InterviewQuestionSet,
    JobDescriptionAnalysis,
    MockFeedback,
    MockQuestion,
    ResumeAnalysis,
    SkillGapAnalysis,
)
from src.utils import format_docs_for_context


def _validate_question_set(result: Any) -> list[InterviewQuestion]:
    if isinstance(result, InterviewQuestionSet):
        return result.questions
    if isinstance(result, dict):
        return InterviewQuestionSet.model_validate(result).questions
    return []


def _format_projects(resume: ResumeAnalysis) -> str:
    if not resume.projects:
        return "None listed."
    lines = []
    for p in resume.projects[:5]:
        tech = ", ".join(p.technologies[:6]) if p.technologies else "unspecified"
        lines.append(f"- {p.name} ({tech}): {p.description[:180] if p.description else 'No details.'}")
    return "\n".join(lines)


def _format_experience(resume: ResumeAnalysis) -> str:
    items = list(resume.internships[:3]) + list(resume.work_experience[:3])
    if not items:
        return "None listed."
    return "\n".join(f"- {item[:180]}" for item in items)


def _build_common_inputs(
    resume: ResumeAnalysis,
    jd: JobDescriptionAnalysis,
    skill_gap: SkillGapAnalysis,
    difficulty: str,
    notes_context: str = "",
) -> dict[str, Any]:
    return {
        "company_name": jd.company_name or "Target company",
        "job_role": jd.job_title or "Target role",
        "difficulty": difficulty,
        "required_skills": ", ".join(jd.required_skills[:18]) or "Not specified",
        "missing_required": ", ".join(skill_gap.missing_required_skills[:10]) or "None",
        "matched_skills": ", ".join(skill_gap.matched_required_skills[:12]) or "None",
        "responsibilities": "; ".join(jd.responsibilities[:4]) or "Not specified",
        "domain_topics": ", ".join((jd.domain_knowledge + jd.relevant_technical_topics)[:8]) or "Not specified",
        "soft_skills": ", ".join((jd.soft_skills + jd.role_expectations)[:5]) or "Communication, ownership",
        "resume_skills": ", ".join(resume.technical_skills[:20]) or "Not specified",
        "projects": _format_projects(resume),
        "experience": _format_experience(resume),
        "notes_context": notes_context or "None.",
    }


def generate_interview_questions(
    category: str,
    difficulty: str,
    num_questions: int,
    resume: ResumeAnalysis,
    jd: JobDescriptionAnalysis,
    skill_gap: SkillGapAnalysis,
    llm: Any,
    notes_docs: Sequence[Any] | None = None,
) -> tuple[list[InterviewQuestion], int]:
    """Generate tailored interview questions; returns (questions, llm_calls_used)."""
    count = max(1, min(int(num_questions), 15))
    notes_context = format_docs_for_context(notes_docs[:3], max_total_chars=2400) if notes_docs else ""
    base = _build_common_inputs(resume, jd, skill_gap, difficulty, notes_context=notes_context)

    structured_llm = llm.with_structured_output(InterviewQuestionSet)
    tech_chain = TECHNICAL_QUESTIONS_PROMPT | structured_llm
    project_chain = PROJECT_RESUME_QUESTIONS_PROMPT | structured_llm
    hr_chain = HR_BEHAVIORAL_QUESTIONS_PROMPT | structured_llm

    # Multi-category requests: use 1 combined structured call for small sets (<= 6),
    # saving 1-2 API round-trips; use bounded RunnableParallel for larger sets (> 6).
    if category in {"Technical & Project (Parallel)", "All Categories (Balanced)"}:
        if category == "Technical & Project (Parallel)":
            tech_count = max(1, (count + 1) // 2)
            proj_count = max(1, count - tech_count)
            breakdown = f"{tech_count} Job Description Technical, {proj_count} Project-Based"
        else:
            tech_count = max(1, count // 2)
            proj_count = max(1, (count - tech_count + 1) // 2) if count >= 2 else 0
            hr_count = max(0, count - tech_count - proj_count)
            parts = [f"{tech_count} Job Description Technical"]
            if proj_count:
                parts.append(f"{proj_count} Project-Based")
            if hr_count:
                parts.append(f"{hr_count} HR & Behavioral")
            breakdown = ", ".join(parts)

        if count <= 6:
            balanced_chain = BALANCED_QUESTIONS_PROMPT | structured_llm
            result = balanced_chain.invoke(
                {**base, "num_questions": count, "category_breakdown": breakdown}
            )
            return _validate_question_set(result)[:count], 1

        branches: dict[str, Any] = {
            "technical": lambda _x: tech_chain.invoke(
                {**base, "category": "Job Description Technical", "num_questions": tech_count}
            )
        }
        if category == "Technical & Project (Parallel)":
            branches["project"] = lambda _x: project_chain.invoke(
                {**base, "category": "Project-Based", "num_questions": proj_count}
            )
        else:
            if proj_count > 0:
                branches["project"] = lambda _x: project_chain.invoke(
                    {**base, "category": "Project-Based", "num_questions": proj_count}
                )
            if hr_count > 0:
                branches["hr"] = lambda _x: hr_chain.invoke(
                    {**base, "category": "HR & Behavioral", "num_questions": hr_count}
                )

        results = RunnableParallel(**branches).invoke(
            {}, config={"max_concurrency": min(len(branches), MAX_PARALLEL_LLM_CALLS)}
        )
        combined: list[InterviewQuestion] = []
        for key in ("technical", "project", "hr"):
            if key in results:
                combined.extend(_validate_question_set(results[key]))
        return combined[:count], len(branches)

    # Conditional routing for single-category requests (always 1 LLM call).
    payload = {**base, "category": category, "num_questions": count}
    if category in {"Resume-Based", "Project-Based", "Internship & Experience"}:
        result = project_chain.invoke(payload)
    elif category == "HR & Behavioral":
        result = hr_chain.invoke(payload)
    else:
        result = tech_chain.invoke(payload)

    return _validate_question_set(result)[:count], 1


def generate_mock_question(
    interview_type: str,
    resume: ResumeAnalysis,
    jd: JobDescriptionAnalysis,
    skill_gap: SkillGapAnalysis,
    asked_questions: Sequence[str],
    llm: Any,
) -> MockQuestion:
    chain = MOCK_QUESTION_PROMPT | llm.with_structured_output(MockQuestion)
    asked_text = "\n".join(f"- {q}" for q in asked_questions[-8:]) or "None yet."
    raw = chain.invoke(
        {
            "company_name": jd.company_name or "Target company",
            "job_role": jd.job_title or "Target role",
            "interview_type": interview_type,
            "required_skills": ", ".join(jd.required_skills[:12]) or "Not specified",
            "missing_required": ", ".join(skill_gap.missing_required_skills[:8]) or "None",
            "projects": _format_projects(resume),
            "experience": _format_experience(resume),
            "asked_questions": asked_text,
        }
    )
    return raw if isinstance(raw, MockQuestion) else MockQuestion.model_validate(raw)


def evaluate_mock_answer(
    interview_type: str,
    question: str,
    student_answer: str,
    jd: JobDescriptionAnalysis,
    llm: Any,
) -> MockFeedback:
    cleaned_answer = (student_answer or "").strip()
    if not cleaned_answer:
        raise ValueError("Please write your answer before submitting for feedback.")

    chain = MOCK_EVALUATION_PROMPT | llm.with_structured_output(MockFeedback)
    raw = chain.invoke(
        {
            "company_name": jd.company_name or "Target company",
            "job_role": jd.job_title or "Target role",
            "interview_type": interview_type,
            "question": question,
            "student_answer": cleaned_answer,
        }
    )
    return raw if isinstance(raw, MockFeedback) else MockFeedback.model_validate(raw)
