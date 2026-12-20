"""Deterministic skill normalization, matching, coverage scoring, and gap guidance.

Skill coverage is computed purely in Python — never guessed by the LLM — so scores
are reproducible, transparent, and easy to defend in interviews.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from src.prompts import SKILL_GAP_RECOMMENDATIONS_PROMPT
from src.schemas import (
    JobDescriptionAnalysis,
    ResumeAnalysis,
    SkillGapAnalysis,
    SkillGapRecommendations,
)

# Explicit alias map for genuinely equivalent technical skill names.
# IMPORTANT: Distinct technologies (e.g., Java vs JavaScript, C vs C++) are NEVER merged.
_SKILL_ALIASES: dict[str, str] = {
    "js": "javascript",
    "ecmascript": "javascript",
    "es6": "javascript",
    "ts": "typescript",
    "py": "python",
    "python3": "python",
    "python 3": "python",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mongo": "mongodb",
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
    "microsoft azure": "azure",
    "node": "node.js",
    "nodejs": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "nextjs": "next.js",
    "vuejs": "vue.js",
    "vue": "vue.js",
    "expressjs": "express.js",
    "express": "express.js",
    "springboot": "spring boot",
    "spring-boot": "spring boot",
    "rest api": "rest apis",
    "restful api": "rest apis",
    "restful apis": "rest apis",
    "rest": "rest apis",
    "k8s": "kubernetes",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "tf": "tensorflow",
    "cpp": "c++",
    "csharp": "c#",
    "dotnet": ".net",
    "oop": "object-oriented programming",
    "oops": "object-oriented programming",
    "object oriented programming": "object-oriented programming",
    "dsa": "data structures and algorithms",
    "data structures & algorithms": "data structures and algorithms",
    "dbms": "database management systems",
    "os": "operating systems",
    "cn": "computer networks",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "genai": "generative ai",
    "llm": "large language models",
    "llms": "large language models",
    "structured query language": "sql",
    "git hub": "github",
    "html5": "html",
    "css3": "css",
    "ms sql": "sql server",
    "mssql": "sql server",
}

# Explicit pairs that share characters/prefixes and MUST remain distinct skills.
_STRICT_NON_EQUIVALENTS: set[frozenset[str]] = {
    frozenset({"java", "javascript"}),
    frozenset({"c", "c++"}),
    frozenset({"c", "c#"}),
    frozenset({"c++", "c#"}),
    frozenset({"sql", "nosql"}),
    frozenset({"react", "react native"}),
    frozenset({"git", "github"}),
    frozenset({"aws", "azure"}),
}


def normalize_skill(skill: str) -> str:
    """Normalize a skill name into a canonical lowercase token for comparison."""
    cleaned = re.sub(r"\s+", " ", (skill or "").strip().lower())
    cleaned = cleaned.strip(".,;:()[]{}")
    return _SKILL_ALIASES.get(cleaned, cleaned)


def _deduplicate_skills(skills: Sequence[str]) -> list[str]:
    """Deduplicate skills by canonical normalized name while keeping readable labels."""
    unique: list[str] = []
    seen: set[str] = set()
    for skill in skills:
        label = (skill or "").strip()
        norm = normalize_skill(label)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        unique.append(label)
    return unique


def _is_partial_match(req_norm: str, resume_norm_set: set[str]) -> bool:
    """Detect conservative partial overlap (e.g., 'docker compose' vs 'docker').

    Never marks known distinct pairs (like Java vs JavaScript) as partial matches.
    """
    if len(req_norm) < 3:
        return False
    req_tokens = set(re.findall(r"[a-z0-9#+.]+", req_norm))
    if not req_tokens:
        return False

    for res_norm in resume_norm_set:
        if frozenset({req_norm, res_norm}) in _STRICT_NON_EQUIVALENTS:
            continue
        res_tokens = set(re.findall(r"[a-z0-9#+.]+", res_norm))
        if not res_tokens:
            continue
        # Require multi-word containment using whole tokens to avoid substring bugs.
        if (len(req_tokens) >= 2 and res_tokens.issubset(req_tokens) and len(res_tokens) >= 1) or (
            len(res_tokens) >= 2 and req_tokens.issubset(res_tokens) and len(req_tokens) >= 1
        ):
            return True
    return False


def _collect_resume_skills(resume: ResumeAnalysis) -> list[str]:
    """Gather all evidenced skills from both skills lists and project tech stacks."""
    all_skills: list[str] = list(resume.technical_skills)
    all_skills.extend(resume.programming_languages)
    all_skills.extend(resume.frameworks_and_libraries)
    all_skills.extend(resume.databases)
    all_skills.extend(resume.tools_and_technologies)
    for project in resume.projects:
        all_skills.extend(project.technologies)
    return _deduplicate_skills(all_skills)


def compute_skill_coverage(matched_count: int, total_count: int) -> float | None:
    """Compute exact required/preferred skill coverage percentage (0-100).

    Formula: (matched_count / total_count) * 100
    Returns None when total_count is 0 so the UI reports 'Unavailable'.
    """
    if total_count <= 0:
        return None
    return round((matched_count / total_count) * 100.0, 1)


def analyze_skill_gap_deterministic(
    resume: ResumeAnalysis,
    jd: JobDescriptionAnalysis,
) -> SkillGapAnalysis:
    """Perform deterministic, reproducible skill gap matching without calling an LLM."""
    resume_skills = _collect_resume_skills(resume)
    resume_norm_map = {normalize_skill(s): s for s in resume_skills}
    resume_norm_set = set(resume_norm_map.keys())

    required_skills = _deduplicate_skills(jd.required_skills)
    preferred_skills = _deduplicate_skills(
        [s for s in jd.preferred_skills if normalize_skill(s) not in {normalize_skill(r) for r in required_skills}]
    )

    matched_req: list[str] = []
    partial_req: list[str] = []
    missing_req: list[str] = []
    for req in required_skills:
        norm = normalize_skill(req)
        if norm in resume_norm_set:
            matched_req.append(req)
        elif _is_partial_match(norm, resume_norm_set):
            partial_req.append(req)
            missing_req.append(req)
        else:
            missing_req.append(req)

    matched_pref: list[str] = []
    missing_pref: list[str] = []
    for pref in preferred_skills:
        norm = normalize_skill(pref)
        if norm in resume_norm_set:
            matched_pref.append(pref)
        else:
            missing_pref.append(pref)

    all_jd_norms = {normalize_skill(s) for s in required_skills + preferred_skills}
    additional_skills = [s for s in resume_skills if normalize_skill(s) not in all_jd_norms]

    req_coverage = compute_skill_coverage(len(matched_req), len(required_skills))
    pref_coverage = compute_skill_coverage(len(matched_pref), len(preferred_skills))

    return SkillGapAnalysis(
        matched_required_skills=matched_req,
        partially_matched_skills=partial_req,
        missing_required_skills=missing_req,
        matched_preferred_skills=matched_pref,
        missing_preferred_skills=missing_pref,
        additional_relevant_skills=additional_skills,
        required_skill_coverage=req_coverage,
        preferred_skill_coverage=pref_coverage,
        total_required_skills=len(required_skills),
        total_preferred_skills=len(preferred_skills),
    )


def enrich_skill_gap_with_recommendations(
    gap: SkillGapAnalysis,
    resume: ResumeAnalysis,
    jd: JobDescriptionAnalysis,
    llm: Any,
) -> SkillGapAnalysis:
    """Attach LLM-generated qualitative strengths and priorities to deterministic metrics."""
    chain = SKILL_GAP_RECOMMENDATIONS_PROMPT | llm.with_structured_output(SkillGapRecommendations)
    projects_text = ", ".join(p.name for p in resume.projects) or "None listed"

    raw = chain.invoke(
        {
            "company_name": jd.company_name or "Target company",
            "job_role": jd.job_title or "Target role",
            "matched_required": ", ".join(gap.matched_required_skills) or "None",
            "partial_matches": ", ".join(gap.partially_matched_skills) or "None",
            "missing_required": ", ".join(gap.missing_required_skills) or "None",
            "missing_preferred": ", ".join(gap.missing_preferred_skills) or "None",
            "additional_skills": ", ".join(gap.additional_relevant_skills[:12]) or "None",
            "responsibilities": "; ".join(jd.responsibilities[:6]) or "Not specified",
            "projects": projects_text,
        }
    )

    recs = raw if isinstance(raw, SkillGapRecommendations) else SkillGapRecommendations.model_validate(raw)
    return gap.model_copy(
        update={
            "strengths": recs.strengths,
            "preparation_priorities": recs.preparation_priorities,
            "recommended_topics": recs.recommended_topics,
            "actionable_recommendations": recs.actionable_recommendations,
        }
    )


def analyze_skill_gap(
    resume: ResumeAnalysis,
    jd: JobDescriptionAnalysis,
    llm: Any | None = None,
) -> SkillGapAnalysis:
    """Run deterministic skill matching and optionally enrich with LLM recommendations."""
    gap = analyze_skill_gap_deterministic(resume, jd)
    if llm is not None:
        return enrich_skill_gap_with_recommendations(gap, resume, jd, llm)
    return gap
