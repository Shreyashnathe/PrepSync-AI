"""Sequential LangChain workflow for generating realistic day-wise study roadmaps.

Pipeline:
  Skill Gap Analysis -> Topic Prioritization Chain -> Structured Roadmap Chain
                     -> Deterministic Time-Budget Enforcement (Python)
"""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda

from src.prompts import ROADMAP_GENERATION_PROMPT, TOPIC_PRIORITIZATION_PROMPT
from src.schemas import (
    JobDescriptionAnalysis,
    PreparationRoadmap,
    ResumeAnalysis,
    SkillGapAnalysis,
    StudySession,
)
from src.utils import validate_preparation_time


def enforce_time_budget(
    roadmap: PreparationRoadmap,
    available_days: int,
    hours_per_day: float,
) -> PreparationRoadmap:
    """Guarantee scheduled study hours never exceed the student's real time budget.

    Any sessions that exceed daily or total capacity are cleanly moved to `deferred_topics`.
    """
    total_budget = round(available_days * hours_per_day, 2)
    day_totals: dict[int, float] = {d: 0.0 for d in range(1, available_days + 1)}
    accepted: list[StudySession] = []
    deferred: list[str] = list(roadmap.deferred_topics)
    running_total = 0.0

    for session in roadmap.sessions:
        day = max(1, min(int(session.day), available_days))
        duration = round(max(0.5, float(session.duration_hours)), 1)

        if running_total + duration <= total_budget + 1e-6:
            # Place on requested day if it fits, otherwise pack into the first day with room.
            target_day = None
            if day_totals[day] + duration <= hours_per_day + 1e-6:
                target_day = day
            else:
                for candidate in range(1, available_days + 1):
                    if day_totals[candidate] + duration <= hours_per_day + 1e-6:
                        target_day = candidate
                        break

            if target_day is not None:
                accepted.append(session.model_copy(update={"day": target_day, "duration_hours": duration}))
                day_totals[target_day] += duration
                running_total += duration
                continue

        # Overflow session is explicitly deferred instead of creating an unrealistic schedule.
        if session.topic not in deferred:
            deferred.append(session.topic)

    accepted.sort(key=lambda s: (s.day, {"High": 0, "Medium": 1, "Low": 2}.get(s.priority, 1)))

    return roadmap.model_copy(
        update={
            "available_days": available_days,
            "hours_per_day": hours_per_day,
            "total_available_hours": total_budget,
            "total_scheduled_hours": round(running_total, 1),
            "sessions": accepted,
            "deferred_topics": deferred,
        }
    )


def build_roadmap_chain(llm: Any) -> Runnable:
    """Compose a sequential LCEL chain: prioritize topics -> generate roadmap."""
    prioritize_chain = TOPIC_PRIORITIZATION_PROMPT | llm | StrOutputParser()
    roadmap_chain = ROADMAP_GENERATION_PROMPT | llm.with_structured_output(PreparationRoadmap)

    def _merge_priorities(payload: dict[str, Any]) -> dict[str, Any]:
        prioritized = prioritize_chain.invoke(payload)
        return {**payload, "prioritized_topics": prioritized}

    return RunnableLambda(_merge_priorities) | roadmap_chain


def generate_preparation_roadmap(
    resume: ResumeAnalysis,
    jd: JobDescriptionAnalysis,
    skill_gap: SkillGapAnalysis,
    available_days: int,
    hours_per_day: float,
    llm: Any,
    study_material_names: Sequence[str] | None = None,
) -> PreparationRoadmap:
    """Generate and time-validate a personalized day-wise placement roadmap."""
    is_valid, err = validate_preparation_time(available_days, hours_per_day)
    if not is_valid:
        raise ValueError(err)

    days = int(available_days)
    hours = float(hours_per_day)
    total_hours = round(days * hours, 2)
    study_files_str = ", ".join(study_material_names) if study_material_names else "None uploaded"
    projects_str = ", ".join(p.name for p in resume.projects) or "None listed"

    chain = build_roadmap_chain(llm)
    raw = chain.invoke(
        {
            "company_name": jd.company_name or "Target company",
            "job_role": jd.job_title or "Target role",
            "available_days": days,
            "hours_per_day": hours,
            "total_hours": total_hours,
            "missing_required": ", ".join(skill_gap.missing_required_skills) or "None",
            "partial_matches": ", ".join(skill_gap.partially_matched_skills) or "None",
            "matched_required": ", ".join(skill_gap.matched_required_skills) or "None",
            "missing_preferred": ", ".join(skill_gap.missing_preferred_skills) or "None",
            "responsibilities": "; ".join(jd.responsibilities[:8]) or "Not specified",
            "projects": projects_str,
            "study_files": study_files_str,
        }
    )

    roadmap = raw if isinstance(raw, PreparationRoadmap) else PreparationRoadmap.model_validate(raw)
    roadmap = roadmap.model_copy(
        update={
            "company_name": jd.company_name or "Target company",
            "job_role": jd.job_title or "Target role",
        }
    )
    return enforce_time_budget(roadmap, available_days=days, hours_per_day=hours)
