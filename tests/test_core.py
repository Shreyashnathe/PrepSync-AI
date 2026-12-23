"""Offline automated unit tests for PrepSync AI (no live Gemini API calls required)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from config import INSUFFICIENT_INFO_MESSAGE
from src.document_loader import extract_jd_text, extract_resume_text, ingest_study_materials, load_local_file
from src.profile_analyzer import analyze_resume_and_jd
from src.question_generator import evaluate_mock_answer, generate_interview_questions
from src.rag_chain import (
    answer_study_question,
    call_with_model_fallback,
    is_transient_model_error,
    needs_query_rewrite,
    stream_study_answer,
)
from src.roadmap_generator import build_roadmap_chain, enforce_time_budget
from src.schemas import (
    InterviewQuestion,
    InterviewQuestionSet,
    JobDescriptionAnalysis,
    MockFeedback,
    PreparationRoadmap,
    ProjectInfo,
    ResumeAnalysis,
    StudySession,
)
from src.skill_analyzer import (
    analyze_skill_gap_deterministic,
    compute_skill_coverage,
    normalize_skill,
)
from src.text_splitter import split_documents
from src.utils import (
    build_answer_markdown_export,
    extract_cited_source_ids,
    format_source_references,
    get_friendly_error_message,
    is_valid_api_key,
    questions_to_markdown,
    redact_personal_contact_info,
    roadmap_to_csv,
    roadmap_to_markdown,
    validate_preparation_time,
    validate_uploaded_file,
)
from src.vector_store import (
    add_chunks_to_vector_store,
    create_vector_store,
    deduplicate_retrieved_chunks,
    retrieve_relevant_chunks,
)


class _DummyUpload:
    """Minimal stand-in for Streamlit's UploadedFile."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


class _FakeStructuredLLM:
    """Mock LLM supporting `with_structured_output` and plain Runnable invocation."""

    def __init__(self, responses_by_schema: dict[type, object], text_response: str = "") -> None:
        self._responses = responses_by_schema
        self._text = text_response

    def with_structured_output(self, schema: type) -> RunnableLambda:
        value = self._responses[schema]
        return RunnableLambda(lambda _inp: value)

    def __call__(self, _prompt: object) -> AIMessage:
        return AIMessage(content=self._text)


class TestDocumentExtractionAndChunking(unittest.TestCase):
    def test_extract_resume_redacts_pii(self) -> None:
        raw = b"Aarav\nEmail: aarav@example.com\nPhone: +91 9876543210\nSkills: Java, Python, Postgres"
        text = extract_resume_text(_DummyUpload("resume.txt", raw), redact_pii=True)
        self.assertNotIn("aarav@example.com", text)
        self.assertNotIn("9876543210", text)
        self.assertIn("[REDACTED_EMAIL]", text)
        self.assertIn("[REDACTED_PHONE]", text)
        self.assertIn("Postgres", text)

    def test_extract_jd_from_paste_and_empty_error(self) -> None:
        self.assertEqual(extract_jd_text(None, "  Java Spring Boot  "), "Java Spring Boot")
        with self.assertRaises(ValueError):
            extract_jd_text(None, "   ")

    def test_load_and_reject_empty_or_bad_extension(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            md_path = os.path.join(td, "notes.md")
            Path(md_path).write_text("# Docker\nContainers share the host kernel.", encoding="utf-8")
            docs, pages = load_local_file(md_path, original_name="notes.md")
            self.assertEqual(pages, 0)
            self.assertEqual(docs[0].metadata["source"], "notes.md")
            self.assertEqual(docs[0].metadata["source_type"], "md")

            empty_path = os.path.join(td, "blank.txt")
            Path(empty_path).write_text("   \n ", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_local_file(empty_path, original_name="blank.txt")

        ok, _ = validate_uploaded_file(_DummyUpload("notes.md", b"hello"))
        self.assertTrue(ok)
        bad, err = validate_uploaded_file(_DummyUpload("bad.exe", b"hello"))
        self.assertFalse(bad)
        self.assertIn("Unsupported file type", err)

    def test_ingest_study_materials_collects_errors(self) -> None:
        res = ingest_study_materials(
            [_DummyUpload("dbms.txt", b"ACID properties ensure reliable transactions."), _DummyUpload("bad.zip", b"x")]
        )
        self.assertEqual(res.loaded_sources, ["dbms.txt"])
        self.assertEqual(len(res.errors), 1)

    def test_chunk_generation_and_metadata_preservation(self) -> None:
        text = ("PostgreSQL B-Tree indexes speed up SELECT queries. " * 35).strip()
        docs = [
            Document(
                page_content=text,
                metadata={"source": "dbms.pdf", "source_type": "pdf", "source_url": None, "page": 4},
            )
        ]
        chunks = split_documents(docs, chunk_size=400, chunk_overlap=80)
        self.assertGreater(len(chunks), 2)
        ids = {c.metadata["chunk_id"] for c in chunks}
        self.assertEqual(len(ids), len(chunks))
        for c in chunks:
            self.assertEqual(c.metadata["source"], "dbms.pdf")
            self.assertEqual(c.metadata["page"], 4)
            self.assertEqual(c.metadata["source_type"], "pdf")


class TestSkillNormalizationAndCoverage(unittest.TestCase):
    def test_skill_normalization_equivalents_and_non_equivalents(self) -> None:
        self.assertEqual(normalize_skill("Postgres"), "postgresql")
        self.assertEqual(normalize_skill("PostgreSQL"), "postgresql")
        self.assertEqual(normalize_skill("JS"), "javascript")
        self.assertEqual(normalize_skill("Amazon Web Services"), "aws")
        # Distinct technologies MUST remain separate.
        self.assertNotEqual(normalize_skill("Java"), normalize_skill("JavaScript"))
        self.assertNotEqual(normalize_skill("C"), normalize_skill("C++"))

    def test_deterministic_required_skill_coverage_calculation(self) -> None:
        resume = ResumeAnalysis(
            technical_skills=["Java", "Spring Boot", "Postgres", "Git", "Python"],
            projects=[ProjectInfo(name="CampusEventHub", technologies=["REST API"])],
        )
        jd = JobDescriptionAnalysis(
            company_name="NimbusTech",
            job_title="Backend Engineer",
            required_skills=["Java", "JavaScript", "Spring Boot", "PostgreSQL", "Docker", "REST APIs"],
            preferred_skills=["Amazon Web Services", "Redis"],
        )
        gap = analyze_skill_gap_deterministic(resume, jd)

        # Matched required: Java, Spring Boot, PostgreSQL, REST APIs => 4 / 6 = 66.7%
        # JavaScript MUST NOT match Java!
        self.assertEqual(gap.total_required_skills, 6)
        self.assertEqual(len(gap.matched_required_skills), 4)
        self.assertIn("JavaScript", gap.missing_required_skills)
        self.assertIn("Docker", gap.missing_required_skills)
        self.assertEqual(gap.required_skill_coverage, 66.7)
        self.assertEqual(gap.preferred_skill_coverage, 0.0)

    def test_empty_required_skills_returns_unavailable(self) -> None:
        self.assertIsNone(compute_skill_coverage(0, 0))
        gap = analyze_skill_gap_deterministic(ResumeAnalysis(), JobDescriptionAnalysis())
        self.assertIsNone(gap.required_skill_coverage)
        self.assertIsNone(gap.preferred_skill_coverage)


class TestRoadmapAndSchemas(unittest.TestCase):
    def test_preparation_time_validation(self) -> None:
        self.assertTrue(validate_preparation_time(7, 3.0)[0])
        self.assertFalse(validate_preparation_time(0, 3.0)[0])
        self.assertFalse(validate_preparation_time(5, 0.1)[0])
        self.assertFalse(validate_preparation_time("abc", 2)[0])

    def test_enforce_time_budget_defers_overflow_topics(self) -> None:
        roadmap = PreparationRoadmap(
            company_name="Acme",
            job_role="SDE",
            sessions=[
                StudySession(day=1, topic="Docker", priority="High", duration_hours=2.0),
                StudySession(day=1, topic="PostgreSQL Indexing", priority="High", duration_hours=2.0),
                StudySession(day=2, topic="Kubernetes", priority="Low", duration_hours=3.0),
            ],
        )
        enforced = enforce_time_budget(roadmap, available_days=2, hours_per_day=2.0)
        self.assertEqual(enforced.total_available_hours, 4.0)
        self.assertLessEqual(enforced.total_scheduled_hours, 4.0)
        self.assertEqual(len(enforced.sessions), 2)
        self.assertIn("Kubernetes", enforced.deferred_topics)

        md = roadmap_to_markdown(enforced)
        csv_text = roadmap_to_csv(enforced)
        self.assertIn("Docker", md)
        self.assertIn("Deferred Topics", md)
        self.assertIn("Duration (hrs)", csv_text)

    def test_pydantic_schema_validation(self) -> None:
        with self.assertRaises(ValidationError):
            MockFeedback(
                technical_correctness="Good",
                completeness="Ok",
                clarity="Clear",
                practice_score=15,  # Out of 1-10 range
            )

    def test_parallel_profile_analysis_and_questions_mocked(self) -> None:
        fake_resume = ResumeAnalysis(
            technical_skills=["Java", "Spring Boot"],
            projects=[ProjectInfo(name="DemoApp", technologies=["Java", "Spring Boot"])],
        )
        fake_jd = JobDescriptionAnalysis(
            company_name="Nimbus",
            job_title="Backend Engineer",
            required_skills=["Java", "Docker"],
        )
        fake_qset = InterviewQuestionSet(
            questions=[
                InterviewQuestion(
                    question="Why use Docker?",
                    category="Job Description Technical",
                    difficulty="Intermediate",
                    topic="Docker",
                    relevance="Mandatory skill",
                    suggested_answer="Docker packages apps with dependencies.",
                    evidence_type="Predicted",
                )
            ]
        )
        fake_fb = MockFeedback(
            technical_correctness="Accurate",
            completeness="Needs example",
            clarity="Clear",
            practice_score=8,
        )
        llm = _FakeStructuredLLM(
            {
                ResumeAnalysis: fake_resume,
                JobDescriptionAnalysis: fake_jd,
                InterviewQuestionSet: fake_qset,
                MockFeedback: fake_fb,
            }
        )

        res, jd = analyze_resume_and_jd("Java Spring Boot", "Need Java and Docker", llm)
        self.assertEqual(res.projects[0].name, "DemoApp")
        self.assertEqual(jd.required_skills, ["Java", "Docker"])

        gap = analyze_skill_gap_deterministic(res, jd)
        qs, calls_used = generate_interview_questions(
            "Technical & Project (Parallel)", "Intermediate", 2, res, jd, gap, llm
        )
        self.assertEqual(len(qs), 1)
        self.assertEqual(calls_used, 1)  # Combined single call for small balanced sets (<= 6)
        self.assertIn("Predicted", questions_to_markdown(qs))

        # Larger multi-category set (> 6) executes bounded RunnableParallel
        qs_large, calls_large = generate_interview_questions(
            "All Categories (Balanced)", "Intermediate", 8, res, jd, gap, llm
        )
        self.assertGreaterEqual(len(qs_large), 1)
        self.assertEqual(calls_large, 3)

        fb = evaluate_mock_answer("Technical", "Why Docker?", "Consistent environments", jd, llm)
        self.assertEqual(fb.practice_score, 8)

    def test_roadmap_uses_single_llm_call(self) -> None:
        call_counter = {"count": 0}

        class _CountingLLM:
            def with_structured_output(self, _schema):
                def _run(_inp):
                    call_counter["count"] += 1
                    return PreparationRoadmap(sessions=[StudySession(day=1, topic="Docker", duration_hours=2.0)])
                return RunnableLambda(_run)

        chain = build_roadmap_chain(_CountingLLM())
        out = chain.invoke(
            {
                "company_name": "Nimbus",
                "job_role": "Backend",
                "available_days": 2,
                "hours_per_day": 2.0,
                "total_hours": 4.0,
                "study_files": "notes.md",
                "missing_required": "Docker",
            }
        )
        self.assertEqual(call_counter["count"], 1)
        self.assertEqual(len(out.sessions), 1)

    def test_needs_query_rewrite_skips_standalone_short_questions(self) -> None:
        hist = [
            {"role": "user", "content": "Explain Spring Boot"},
            {"role": "assistant", "content": "Spring Boot simplifies Java apps."},
        ]
        for q in ["What is Docker?", "Explain Redis", "Define ACID properties", "What are HTTP status codes?"]:
            self.assertFalse(needs_query_rewrite(q, hist), f"Should NOT rewrite standalone: {q}")
        for q in ["How does it work?", "What about indexing?", "Elaborate on that"]:
            self.assertTrue(needs_query_rewrite(q, hist), f"Should rewrite follow-up: {q}")

    def test_incremental_faiss_add_and_deduplication(self) -> None:
        emb = FakeEmbeddings(size=384)
        doc1 = Document(page_content="Docker packages applications into containers.", metadata={"source": "a.md", "chunk_id": "a1"})
        store = create_vector_store([doc1], emb)
        doc2 = Document(page_content="Redis caches hot API responses in memory.", metadata={"source": "b.md", "chunk_id": "b1"})
        store = add_chunks_to_vector_store(store, [doc2], emb)
        hits = retrieve_relevant_chunks(store, "Redis cache", top_k=2)
        self.assertEqual(len(hits), 2)

        dup_docs = [
            Document(page_content="Docker packages applications into portable containers.", metadata={"source": "a.md"}),
            Document(page_content="Docker packages applications into portable containers.", metadata={"source": "a.md"}),
            Document(page_content="PostgreSQL uses B-Tree indexes for faster reads.", metadata={"source": "b.md"}),
        ]
        deduped = deduplicate_retrieved_chunks(dup_docs)
        self.assertEqual(len(deduped), 2)

    def test_stream_study_answer_yields_tokens_and_metadata(self) -> None:
        chunks = split_documents([Document(page_content="Redis is an in-memory cache.", metadata={"source": "notes.md"})])
        store = create_vector_store(chunks, FakeEmbeddings(size=384))
        fake_llm = RunnableLambda(lambda _p: AIMessage(content="Redis caches data [Source 1]."))
        gen, meta = stream_study_answer("What is Redis?", store, fake_llm, top_k=1)
        output = "".join(gen)
        self.assertIn("Redis", output)
        self.assertEqual(meta["cited_source_ids"], [1])
        self.assertEqual(meta["llm_calls"], 1)
        self.assertIsNotNone(meta["ttft_ms"])

    def test_model_fallback_on_503_and_no_fallback_on_auth_error(self) -> None:
        self.assertTrue(is_transient_model_error(Exception("503 UNAVAILABLE high demand")))
        self.assertTrue(is_transient_model_error(Exception("504 DEADLINE_EXCEEDED")))
        self.assertFalse(is_transient_model_error(Exception("403 API_KEY_INVALID")))

        tried: list[str] = []

        def _op(model_name: str) -> str:
            tried.append(model_name)
            if len(tried) == 1:
                raise RuntimeError("503 UNAVAILABLE")
            return f"ok:{model_name}"

        result, used = call_with_model_fallback(_op, llm_factory=lambda m: m, primary_model="gemini-3.5-flash")
        self.assertEqual(result, "ok:gemini-3.5-flash-lite")
        self.assertEqual(used, "gemini-3.5-flash-lite")
        self.assertEqual(tried, ["gemini-3.5-flash", "gemini-3.5-flash-lite"])

        auth_tried: list[str] = []

        def _auth_fail(model_name: str) -> str:
            auth_tried.append(model_name)
            raise RuntimeError("API_KEY_INVALID")

        with self.assertRaises(RuntimeError):
            call_with_model_fallback(_auth_fail, llm_factory=lambda m: m, primary_model="gemini-3.5-flash")
        self.assertEqual(auth_tried, ["gemini-3.5-flash"])


class TestRAGSourcesAndErrors(unittest.TestCase):
    def test_source_references_and_citations(self) -> None:
        docs = [
            Document(
                page_content="Docker volumes persist database data.",
                metadata={"source": "docker.pdf", "source_type": "pdf", "page": 2, "chunk_id": "chunk-0001"},
            )
        ]
        refs = format_source_references(docs)
        self.assertEqual(refs[0]["source_name"], "docker.pdf")
        self.assertEqual(refs[0]["page"], 2)
        self.assertEqual(extract_cited_source_ids("See [Source 1] and [Source 9].", [1]), [1])

        exported = build_answer_markdown_export(
            "What are volumes?",
            "They persist data [Source 1].",
            refs,
            [1],
            general_note="Extra note",
            response_time=0.8,
        )
        self.assertIn("Cited by model", exported)
        self.assertIn("Not From Uploaded Notes", exported)

    def test_rag_pipeline_with_real_faiss_and_mocked_llm(self) -> None:
        chunks = split_documents(
            [
                Document(
                    page_content="Redis is an in-memory key-value store used for caching hot API responses.",
                    metadata={"source": "notes.md", "source_type": "md", "page": None},
                )
            ]
        )
        store = create_vector_store(chunks, FakeEmbeddings(size=384))
        fake_llm = RunnableLambda(
            lambda _p: AIMessage(content="Redis caches hot API responses in memory [Source 1].")
        )
        response = answer_study_question(
            question="Explain Redis for my interview.",
            vector_store=store,
            llm=fake_llm,
            top_k=1,
            company_name="Nimbus",
            job_role="Backend Engineer",
        )
        self.assertIn("Redis", response.answer)
        self.assertEqual(response.cited_source_ids, [1])
        self.assertEqual(response.retrieved_count, 1)

    def test_rag_general_knowledge_fallback_has_no_citations(self) -> None:
        fake_llm = RunnableLambda(lambda _p: AIMessage(content="General explanation without citations."))
        res = answer_study_question(
            question="Explain CAP theorem.",
            vector_store=None,
            llm=fake_llm,
            allow_general_knowledge=True,
        )
        self.assertEqual(res.answer, INSUFFICIENT_INFO_MESSAGE)
        self.assertTrue(res.used_general_knowledge)
        self.assertEqual(res.sources, [])
        self.assertEqual(res.cited_source_ids, [])

    def test_api_key_and_friendly_errors(self) -> None:
        self.assertFalse(is_valid_api_key("your_google_api_key_here"))
        self.assertTrue(is_valid_api_key("AIzaSyDummyKey123456"))
        self.assertIn("Invalid Gemini API key", get_friendly_error_message(Exception("API_KEY_INVALID")))
        self.assertIn("quota", get_friendly_error_message(Exception("429 RESOURCE_EXHAUSTED")).lower())
        self.assertNotIn("bad@mail.com", redact_personal_contact_info("contact bad@mail.com"))


if __name__ == "__main__":
    unittest.main()
