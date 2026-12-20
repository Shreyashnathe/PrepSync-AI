"""Pydantic schemas for validated structured LLM outputs across PrepSync AI."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class ProjectInfo(BaseModel):
    """A single project extracted from the student's resume."""

    name: str = Field(description="Project title exactly as mentioned in the resume.")
    description: str = Field(
        default="",
        description="Brief factual summary strictly from the resume (no invented features).",
    )
    technologies: list[str] = Field(
        default_factory=list,
        description="Technologies, libraries, or tools explicitly used in this project.",
    )


class ResumeAnalysis(BaseModel):
    """Structured information extracted strictly from the student's resume."""

    education: list[str] = Field(
        default_factory=list,
        description="Degrees, branches, institutions, graduation years, or GPA if listed.",
    )
    technical_skills: list[str] = Field(
        default_factory=list,
        description="Combined list of all technical skills, languages, frameworks, DBs, and tools.",
    )
    programming_languages: list[str] = Field(default_factory=list)
    frameworks_and_libraries: list[str] = Field(default_factory=list)
    databases: list[str] = Field(default_factory=list)
    tools_and_technologies: list[str] = Field(default_factory=list)
    projects: list[ProjectInfo] = Field(default_factory=list)
    internships: list[str] = Field(
        default_factory=list,
        description="Internship roles, companies, and factual bullet summaries.",
    )
    work_experience: list[str] = Field(
        default_factory=list,
        description="Relevant work or leadership/volunteer experience mentioned in the resume.",
    )
    certifications: list[str] = Field(default_factory=list)


class JobDescriptionAnalysis(BaseModel):
    """Structured requirements extracted from the target company's job description."""

    job_title: str = Field(default="", description="Extracted job title or role name.")
    company_name: str = Field(
        default="",
        description="Company name if explicitly mentioned in the job description.",
    )
    required_skills: list[str] = Field(
        default_factory=list,
        description="Mandatory technical skills, languages, frameworks, DBs, or tools.",
    )
    preferred_skills: list[str] = Field(
        default_factory=list,
        description="Nice-to-have or preferred technical skills clearly distinguished from mandatory.",
    )
    responsibilities: list[str] = Field(
        default_factory=list,
        description="Core responsibilities and expected day-to-day work.",
    )
    required_qualifications: list[str] = Field(
        default_factory=list,
        description="Degree, coursework, GPA, or eligibility requirements.",
    )
    domain_knowledge: list[str] = Field(
        default_factory=list,
        description="CS fundamentals or domain areas (e.g., DBMS, OS, REST APIs, distributed systems).",
    )
    tools_and_technologies: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    experience_requirements: str = Field(
        default="Not specified",
        description="Required years of experience or fresher/new-grad eligibility.",
    )
    role_expectations: list[str] = Field(default_factory=list)
    relevant_technical_topics: list[str] = Field(
        default_factory=list,
        description="High-value technical interview topics relevant to this role.",
    )


class SkillGapRecommendations(BaseModel):
    """LLM-generated qualitative advice accompanying deterministic skill-gap results."""

    strengths: list[str] = Field(
        default_factory=list,
        description="Concrete resume strengths that align well with the job description.",
    )
    preparation_priorities: list[str] = Field(
        default_factory=list,
        description="Ordered action priorities starting with missing mandatory skills.",
    )
    recommended_topics: list[str] = Field(
        default_factory=list,
        description="Focused technical topics the student should study next.",
    )
    actionable_recommendations: list[str] = Field(
        default_factory=list,
        description="Practical steps (revision, practice, framing projects) tailored to this role.",
    )


class SkillGapAnalysis(BaseModel):
    """Combined deterministic skill match metrics plus actionable recommendations."""

    matched_required_skills: list[str] = Field(default_factory=list)
    partially_matched_skills: list[str] = Field(default_factory=list)
    missing_required_skills: list[str] = Field(
        default_factory=list,
        description="Required skills not evidenced in the resume.",
    )
    matched_preferred_skills: list[str] = Field(default_factory=list)
    missing_preferred_skills: list[str] = Field(
        default_factory=list,
        description="Preferred skills not evidenced in the resume.",
    )
    additional_relevant_skills: list[str] = Field(default_factory=list)
    required_skill_coverage: Optional[float] = Field(
        default=None,
        description="Deterministic percentage (0-100), or None when no required skills exist.",
    )
    preferred_skill_coverage: Optional[float] = Field(
        default=None,
        description="Deterministic preferred skill coverage (0-100), or None if unavailable.",
    )
    total_required_skills: int = 0
    total_preferred_skills: int = 0
    strengths: list[str] = Field(default_factory=list)
    preparation_priorities: list[str] = Field(default_factory=list)
    recommended_topics: list[str] = Field(default_factory=list)
    actionable_recommendations: list[str] = Field(default_factory=list)


class StudySession(BaseModel):
    """One focused study block inside the day-wise preparation roadmap."""

    day: int = Field(ge=1, description="1-based day number.")
    topic: str = Field(description="Topic or skill name to study.")
    priority: Literal["High", "Medium", "Low"] = Field(default="High")
    duration_hours: float = Field(gt=0, description="Estimated study duration in hours.")
    subtopics: list[str] = Field(default_factory=list)
    learning_objective: str = Field(default="")
    practice_activity: str = Field(default="")
    study_material_ref: str = Field(
        default="General study / personal notes",
        description="Matching uploaded study material filename if available.",
    )


class PreparationRoadmap(BaseModel):
    """Validated realistic day-wise placement preparation roadmap."""

    company_name: str = ""
    job_role: str = ""
    available_days: int = 1
    hours_per_day: float = 1.0
    total_available_hours: float = 1.0
    total_scheduled_hours: float = 0.0
    strategy_summary: str = Field(default="")
    sessions: list[StudySession] = Field(default_factory=list)
    deferred_topics: list[str] = Field(
        default_factory=list,
        description="Important topics deferred when available preparation time is tight.",
    )


class InterviewQuestion(BaseModel):
    """A single tailored interview question with interview-ready guidance."""

    question: str
    category: str
    difficulty: Literal["Beginner", "Intermediate", "Advanced"] = "Intermediate"
    topic: str = Field(default="General")
    relevance: str = Field(default="", description="Why this question matters for the role.")
    suggested_answer: str = Field(
        default="",
        description="Concise, technically accurate answer or customizable framework.",
    )
    key_points: list[str] = Field(default_factory=list)
    evidence_type: Literal["Predicted", "Documented Previous Question"] = Field(
        default="Predicted",
        description="Distinguish AI-predicted questions from documented uploaded interview questions.",
    )


class InterviewQuestionSet(BaseModel):
    """Collection of generated interview questions."""

    questions: list[InterviewQuestion] = Field(default_factory=list)


class MockQuestion(BaseModel):
    """Single question generated for a text-based practice mock interview."""

    question: str
    category: str
    topic: str = "General"
    hint: str = Field(default="", description="Optional short hint without giving away the answer.")


class MockFeedback(BaseModel):
    """Structured AI-generated practice feedback (not a real hiring evaluation)."""

    technical_correctness: str = Field(description="Feedback on factual/technical accuracy.")
    completeness: str = Field(description="Feedback on depth and whether key aspects were covered.")
    clarity: str = Field(description="Feedback on structure, conciseness, and communication.")
    missing_points: list[str] = Field(default_factory=list)
    improved_answer: str = Field(default="")
    improvement_suggestions: list[str] = Field(default_factory=list)
    practice_score: int = Field(
        ge=1,
        le=10,
        description="AI-generated practice assessment score from 1 to 10 (not an actual hiring score).",
    )
