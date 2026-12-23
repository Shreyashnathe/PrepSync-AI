"""Optimized preparation roadmap generator (single LLM call + deterministic priority).

Previously, roadmap generation made 2 sequential LLM calls (topic prioritization -> schedule).
Topic prioritization follows deterministic rules, so computing it in Python cuts roadmap
LLM API calls by 50% (2 -> 1) and eliminates an entire network round-trip.
"""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.runnables import Runnable, RunnableLambda

from src.prompts import ROADMAP_GENERATION_PROMPT
from src.schemas import (
    JobDescriptionAnalysis,
    PreparationRoadmap,
    ResumeAnalysis,
    SkillGapAnalysis,
    StudySession,
)
from src.utils import validate_preparation_time


def build_prioritized_topic_plan(
    resume: ResumeAnalysis,
    jd: JobDescriptionAnalysis,
    skill_gap: SkillGapAnalysis,
    study_material_names: Sequence[str] | None = None,
) -> str:
    """Deterministically rank preparation topics in <1 ms (saves 1 full LLM call)."""
    lines: list[str] = []
    rank = 1

    def _add(priority: str, label: str, items: Sequence[str]) -> None:
        nonlocal rank
        if not items:
            return
        lines.append(f"{rank}. [{priority}] {label}: {', '.join(items)}")
        rank += 1

    # Rule 1: Missing or unverified mandatory skills (highest priority)
    _add("High", "Missing/unverified required skills", skill_gap.missing_required_skills)
    # Rule 2: Partially matched skills to verify and strengthen
    _add("High", "Partially matched skills to verify", skill_gap.partially_matched_skills)
    # Rule 3: Core technical responsibilities from the JD
    _add("High", "JD technical responsibilities", jd.responsibilities[:5])
    # Rule 4: Revision of existing matched required skills
    _add("Medium", "Revise matched required skills", skill_gap.matched_required_skills)
    # Rule 5: Resume & project-based interview preparation
    project_names = [p.name for p in resume.projects[:5]]
    _add("Medium", "Resume & project deep dive", project_names)
    # Rule 6: Preferred skills, HR prep & mock interview revision (lower priority)
    _add("Low", "Preferred skills (if time permits)", skill_gap.missing_preferred_skills[:5])
    lines.append(f"{rank}. [Low] HR, behavioral (STAR) & final mock revision")

    if study_material_names:
        lines.append(f"Available uploaded study files: {', '.join(study_material_names)}")
    return "\n".join(lines)


def enforce_time_budget(
    roadmap: PreparationRoadmap,
    available_days: int,
    hours_per_day: float,
) -> PreparationRoadmap:
    """Guarantee scheduled study hours never exceed the student's real time budget."""
    total_budget = round(available_days * hours_per_day, 2)
    day_totals: dict[int, float] = {d: 0.0 for d in range(1, available_days + 1)}
    accepted: list[StudySession] = []
    deferred: list[str] = list(roadmap.deferred_topics)
    running_total = 0.0

    for session in roadmap.sessions:
        day = max(1, min(int(session.day), available_days))
        duration = round(max(0.5, float(session.duration_hours)), 1)

        if running_total + duration <= total_budget + 1e-6:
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
    """Build a single-call LCEL roadmap chain (uses deterministic prioritization if missing)."""
    roadmap_chain = ROADMAP_GENERATION_PROMPT | llm.with_structured_output(PreparationRoadmap)

    def _ensure_priorities(payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("prioritized_topics"):
            return payload
        fallback = (
            f"1. [High] Missing required: {payload.get('missing_required', 'None')}\n"
            f"2. [High] Responsibilities: {payload.get('responsibilities', 'Not specified')}\n"
            f"3. [Medium] Revise matched: {payload.get('matched_required', 'None')}\n"
            f"4. [Medium] Projects: {payload.get('projects', 'None')}\n"
            "5. [Low] HR & final revision"
        )
        return {**payload, "prioritized_topics": fallback}

    return RunnableLambda(_ensure_priorities) | roadmap_chain


def generate_preparation_roadmap(
    resume: ResumeAnalysis,
    jd: JobDescriptionAnalysis,
    skill_gap: SkillGapAnalysis,
    available_days: int,
    hours_per_day: float,
    llm: Any,
    study_material_names: Sequence[str] | None = None,
) -> PreparationRoadmap:
    """Generate and time-validate a personalized roadmap using 1 structured LLM call."""
    is_valid, err = validate_preparation_time(available_days, hours_per_day)
    if not is_valid:
        raise ValueError(err)

    days = int(available_days)
    hours = float(hours_per_day)
    total_hours = round(days * hours, 2)
    study_files_str = ", ".join(study_material_names) if study_material_names else "None uploaded"
    prioritized_plan = build_prioritized_topic_plan(resume, jd, skill_gap, study_material_names)

    chain = build_roadmap_chain(llm)
    raw = chain.invoke(
        {
            "company_name": jd.company_name or "Target company",
            "job_role": jd.job_title or "Target role",
            "available_days": days,
            "hours_per_day": hours,
            "total_hours": total_hours,
            "study_files": study_files_str,
            "prioritized_topics": prioritized_plan,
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
