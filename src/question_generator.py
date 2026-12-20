"""Personalized interview question generation and lightweight text mock interviews.

Demonstrates:
- Separate prompt templates per category.
- `RunnableParallel` for running independent question-generation chains together.
- Conditional routing based on selected question category.
- Pydantic structured outputs for questions and mock-interview feedback.
"""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.runnables import RunnableParallel

from src.prompts import (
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
        return "No projects explicitly listed on the resume."
    lines = []
    for p in resume.projects:
        tech = ", ".join(p.technologies) if p.technologies else "technologies not specified"
        lines.append(f"- {p.name} ({tech}): {p.description or 'No detailed description provided.'}")
    return "\n".join(lines)


def _format_experience(resume: ResumeAnalysis) -> str:
    items = list(resume.internships) + list(resume.work_experience)
    if not items:
        return "No internships or prior work experience listed."
    return "\n".join(f"- {item}" for item in items)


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
        "required_skills": ", ".join(jd.required_skills) or "Not specified",
        "missing_required": ", ".join(skill_gap.missing_required_skills) or "None",
        "matched_skills": ", ".join(skill_gap.matched_required_skills) or "None",
        "responsibilities": "; ".join(jd.responsibilities[:6]) or "Not specified",
        "domain_topics": ", ".join(jd.domain_knowledge + jd.relevant_technical_topics[:6]) or "Not specified",
        "soft_skills": ", ".join(jd.soft_skills + jd.role_expectations[:4]) or "Communication, teamwork, ownership",
        "resume_skills": ", ".join(resume.technical_skills) or "Not specified",
        "projects": _format_projects(resume),
        "experience": _format_experience(resume),
        "education": "; ".join(resume.education) or "Not specified",
        "notes_context": notes_context or "No uploaded interview experience notes provided.",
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
) -> list[InterviewQuestion]:
    """Generate tailored interview questions using category routing and RunnableParallel."""
    count = max(1, min(int(num_questions), 20))
    notes_context = format_docs_for_context(notes_docs[:4]) if notes_docs else ""
    base = _build_common_inputs(resume, jd, skill_gap, difficulty, notes_context=notes_context)

    tech_chain = TECHNICAL_QUESTIONS_PROMPT | llm.with_structured_output(InterviewQuestionSet)
    project_chain = PROJECT_RESUME_QUESTIONS_PROMPT | llm.with_structured_output(InterviewQuestionSet)
    hr_chain = HR_BEHAVIORAL_QUESTIONS_PROMPT | llm.with_structured_output(InterviewQuestionSet)

    # Parallel multi-category generation using RunnableParallel.
    if category == "Technical & Project (Parallel)":
        tech_count = max(1, (count + 1) // 2)
        proj_count = max(1, count - tech_count)
        parallel = RunnableParallel(
            technical=tech_chain.with_config(run_name="technical_questions"),
            project=project_chain.with_config(run_name="project_questions"),
        )
        # Prepare distinct inputs for each parallel branch.
        tech_input = {**base, "category": "Job Description Technical", "num_questions": tech_count}
        proj_input = {**base, "category": "Project-Based", "num_questions": proj_count}
        combined_chain = RunnableParallel(
            technical=(lambda _x: tech_chain.invoke(tech_input)),
            project=(lambda _x: project_chain.invoke(proj_input)),
        )
        _ = parallel  # Keep explicit declarative example readable for interviews.
        results = combined_chain.invoke({})
        combined = _validate_question_set(results["technical"]) + _validate_question_set(results["project"])
        return combined[:count]

    if category == "All Categories (Balanced)":
        tech_count = max(1, count // 2)
        proj_count = max(1, (count - tech_count + 1) // 2) if count >= 2 else 0
        hr_count = max(0, count - tech_count - proj_count)

        branches: dict[str, Any] = {
            "technical": lambda _x: tech_chain.invoke(
                {**base, "category": "Job Description Technical", "num_questions": tech_count}
            ),
        }
        if proj_count > 0:
            branches["project"] = lambda _x: project_chain.invoke(
                {**base, "category": "Project-Based", "num_questions": proj_count}
            )
        if hr_count > 0:
            branches["hr"] = lambda _x: hr_chain.invoke(
                {**base, "category": "HR & Behavioral", "num_questions": hr_count}
            )

        results = RunnableParallel(**branches).invoke({})
        combined: list[InterviewQuestion] = []
        for key in ("technical", "project", "hr"):
            if key in results:
                combined.extend(_validate_question_set(results[key]))
        return combined[:count]

    # Conditional routing for single-category selection.
    payload = {**base, "category": category, "num_questions": count}
    if category in {"Resume-Based", "Project-Based", "Internship & Experience"}:
        result = project_chain.invoke(payload)
    elif category == "HR & Behavioral":
        result = hr_chain.invoke(payload)
    else:
        # JD Technical, Skill Gap-Based, Scenario-Based Technical
        result = tech_chain.invoke(payload)

    return _validate_question_set(result)[:count]


# ---------------------------------------------------------------------------
# Lightweight Text-Based AI Mock Interview (Optional Module 6)
# ---------------------------------------------------------------------------


def generate_mock_question(
    interview_type: str,
    resume: ResumeAnalysis,
    jd: JobDescriptionAnalysis,
    skill_gap: SkillGapAnalysis,
    asked_questions: Sequence[str],
    llm: Any,
) -> MockQuestion:
    """Generate the next non-repeating question for a text-based practice interview."""
    chain = MOCK_QUESTION_PROMPT | llm.with_structured_output(MockQuestion)
    asked_text = "\n".join(f"- {q}" for q in asked_questions[-10:]) or "None yet."
    raw = chain.invoke(
        {
            "company_name": jd.company_name or "Target company",
            "job_role": jd.job_title or "Target role",
            "interview_type": interview_type,
            "required_skills": ", ".join(jd.required_skills) or "Not specified",
            "missing_required": ", ".join(skill_gap.missing_required_skills) or "None",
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
    """Evaluate a student's written mock interview answer into structured feedback."""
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
