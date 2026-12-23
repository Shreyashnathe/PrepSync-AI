# PrepSync AI — RAG-Based Personalized Placement Preparation Assistant

**Personalized Preparation for Every Company and Every Role.**

PrepSync AI helps final-year engineering students prepare specifically for each target company and job role. By combining structured **Resume & Job Description Analysis**, deterministic **Skill Gap Scoring**, realistic **Day-Wise Study Roadmaps**, **Tailored Interview Questions**, a **RAG Study Assistant** grounded in your own notes, and an optional **Text Mock Interview**, PrepSync AI replaces scattered generic prep with one focused Streamlit workspace.

---

## Problem Statement

Students preparing for campus and off-campus placements often rely on generic question banks and scattered notes without clearly knowing:
- Which mandatory skills are required for the specific role.
- Which required skills are already evidenced on their resume vs unverified.
- How to fit the highest-priority topics into limited preparation days.
- Which questions interviewers may ask about their actual projects.
- How to turn their own PDF/Markdown study notes into interview-ready answers.

## Proposed Solution

Refactored from **DocuDev AI**, PrepSync AI reuses the modular LangChain document loader, `RecursiveCharacterTextSplitter`, local Hugging Face embeddings (`all-MiniLM-L6-v2`), FAISS vector index, Gemini LLM wrapper, and metadata-backed citations — and layers structured Pydantic outputs, `RunnableParallel`, sequential prioritization chains, deterministic Python skill-coverage math, and a 6-tab Streamlit UI on top.

---

## Core Features

1. **Dashboard**: Honest readiness metrics (shows `—` until analysis runs), target company/role, available prep hours, indexed study docs, and recommended next action.
2. **Resume & JD Analysis**: Parallel structured extraction via `RunnableParallel` + Pydantic (`with_structured_output`), deterministic skill normalization & required coverage formula, student review/edit controls, partial/missing/preferred breakdowns, strengths, and priorities.
3. **Preparation Roadmap**: Sequential LCEL chain (`topic prioritization → day-wise schedule`) with strict Python time-budget enforcement (`total_scheduled_hours <= available_days × hours_per_day`), deferred topic tracking, regeneration after time changes, and Markdown/CSV exports.
4. **Interview Questions**: Category-specific prompt templates (`RunnableParallel` for multi-category generation), difficulty levels, strict anti-fabrication rules for resume projects, `Predicted` vs `Documented Previous Question` badges, reveal/hide answers, and Markdown export.
5. **AI Study Assistant (RAG)**: Multi-file PDF/TXT/MD study notes indexed locally in FAISS (`1000/200` chunks, `all-MiniLM-L6-v2`), follow-up query rewriting, target-role personalization, 3 explanation modes, opt-in separately labeled general-knowledge supplement (zero citations), and verifiable metadata-backed source cards.
6. **Mock Interview (Optional)**: Text-based practice rounds returning structured feedback (technical correctness, completeness, clarity, missing points, improved answer, AI practice score 1–10 clearly labeled as practice-only).

---

## Technology Stack

| Layer | Technology |
|-------|------------|
| Language | Python |
| GenAI Framework | LangChain (modern modular APIs + LCEL) |
| LLM | Google Gemini API (`langchain-google-genai`) |
| Structured Outputs | Pydantic v2 + `with_structured_output()` |
| Embeddings | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` (local CPU) |
| Vector Store | FAISS (`faiss-cpu`) |
| Document Loading | `PyPDFLoader`, `TextLoader`, `pypdf` |
| Text Splitting | `RecursiveCharacterTextSplitter` |
| Frontend UI | Streamlit |
| Configuration | `python-dotenv` |
| Version Control | Git & GitHub |

---

## System Architecture

```mermaid
flowchart TD
    R["Resume (PDF/TXT, PII-redacted)"] --> P["RunnableParallel Extraction"]
    JD["Job Description (File / Paste)"] --> P
    P --> LLM1["Gemini + Pydantic (ResumeAnalysis / JDAnalysis)"]
    LLM1 --> SG["Deterministic Skill Analyzer (Normalize + Coverage %)"]
    SG --> RM["Sequential Roadmap Chain (Prioritize -> Schedule -> Budget Cap)"]
    SG --> QG["Interview Question Generator (RunnableParallel + Routing)"]
    SG --> MK["Optional Mock Interview (Structured Feedback)"]

    SN["Study Materials (PDF / TXT / MD)"] --> LD["Document Loaders + Text Splitter (1000 / 200)"]
    LD --> EMB["HuggingFace Embeddings (all-MiniLM-L6-v2, cached)"]
    EMB --> VS["FAISS Vector Store (Session State)"]

    Q["Student Question"] --> RW["Follow-up Rewriter (Bounded History)"]
    RW --> RET["FAISS Retriever (top-k = 4)"]
    VS --> RET
    RET --> RAG["LCEL RAG Chain (Context + Profile + JD + Mode)"]
    LLM1 --> RAG
    RAG --> OUT["Grounded Answer + Metadata Source Citations"]
```

---

## Complete Application Workflow

1. Enter target company, job role, available preparation days, and daily study hours in the sidebar.
2. Upload your resume (`PDF`/`TXT`) and upload or paste the job description (`PDF`/`TXT`/`MD`).
3. Click **Analyze profile** → PII is redacted from the resume → `RunnableParallel` runs independent Resume & JD extraction chains → deterministic Python logic calculates required/preferred skill coverage → Gemini adds qualitative priorities.
4. Review and optionally edit extracted skills before generating downstream artifacts.
5. Generate your time-capped **Preparation Roadmap** and export as Markdown or CSV.
6. Generate tailored **Interview Questions** (with optional parallel generation across categories).
7. Upload study notes and click **Process study materials** to build the local FAISS index for the **AI Study Assistant** tab.
8. Optionally practice in the **Mock Interview** tab.

---

## Project Folder Structure

```text
PrepSync-AI/
├── app.py                        # 6-tab Streamlit application
├── config.py                     # Settings, limits, modes, privacy notice
├── requirements.txt              # Compatible Python dependencies
├── .env.example                  # Gemini API environment template
├── .gitignore                    # Excludes secrets, venv, caches, local indexes
├── README.md                     # Documentation
├── src/
│   ├── __init__.py
│   ├── document_loader.py        # Resume/JD/study-note loaders + PII redaction
│   ├── text_splitter.py          # RecursiveCharacterTextSplitter + metadata
│   ├── embeddings.py             # Local all-MiniLM-L6-v2 embedding loader
│   ├── vector_store.py           # FAISS index creation & similarity retriever
│   ├── prompts.py                # Dedicated prompt templates for all modules
│   ├── schemas.py                # Validated Pydantic output models
│   ├── profile_analyzer.py       # RunnableParallel Resume & JD extractor
│   ├── skill_analyzer.py         # Normalization, exact coverage %, recommendations
│   ├── roadmap_generator.py      # Sequential chain + time-budget enforcement
│   ├── question_generator.py     # Parallel/routed questions + mock interview
│   ├── rag_chain.py              # Personalized RAG assistant pipeline
│   └── utils.py                  # Validation, PII scrubbing, exports, errors
├── sample_data/
│   ├── sample_resume.txt
│   ├── sample_job_description.txt
│   └── sample_study_notes.md
├── tests/
│   ├── __init__.py
│   └── test_core.py              # Offline unit tests (mocked LLMs)
└── .streamlit/
    └── config.toml               # Navy-blue, slate, and purple dark theme
```

---

## Installation & Execution (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and add your GOOGLE_API_KEY and GEMINI_MODEL (default: gemini-3.5-flash)
python -m streamlit run app.py
```

Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/). Change `GEMINI_MODEL` inside `.env` anytime (e.g., `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.8-flash`) without editing Python code.

---

## Sample Inputs & Expected Behavior

Use the fictional files in `sample_data/`:
- `sample_resume.txt`: Aarav Mehta (Java, Spring Boot, Postgres, REST APIs, CampusEventHub project).
- `sample_job_description.txt`: NimbusTech Junior Backend Engineer (requires Java, Spring Boot, REST APIs, SQL, PostgreSQL, Docker, Git, DSA).
- `sample_study_notes.md`: Docker, PostgreSQL indexing/ACID, Spring Boot annotations, and Redis caching notes.

Expected highlights:
- `Postgres` normalizes to `PostgreSQL` (matched!), while `Java` does **not** falsely match `JavaScript`.
- `Docker` is flagged as *missing/unverified in resume* and prioritized on Day 1 of the roadmap.
- Asking *"Explain Docker for my upcoming interview"* retrieves `sample_study_notes.md` with `[Source 1]` citations.

---

## Automated Tests

Run offline unit tests (no live API calls required):

```powershell
python -m unittest discover -s tests -v
```

### Manual Testing Scenarios

1. Upload `sample_resume.txt` and paste `sample_job_description.txt` → click **Analyze profile**.
2. Verify matched/missing skills and deterministic required coverage percentage.
3. Edit a skill in **Review & correct extracted skills** and verify coverage recomputes immediately.
4. Generate a 5-day × 2 hrs/day roadmap and confirm scheduled hours never exceed 10.0 hrs.
5. Generate **Technical & Project (Parallel)** questions and reveal suggested answers.
6. Upload `sample_study_notes.md` and click **Process study materials**.
7. Ask a relevant question (e.g., *"Explain Docker volumes"*) and verify `[Source N]` cards.
8. Ask an unsupported question (e.g., *"Explain Kafka partitioning"*) with general-knowledge toggle off and confirm refusal.
9. Toggle general-knowledge supplement on and verify it appears separately with zero citations.
10. Change target company or click **Reset application** and confirm dependent outputs clear cleanly.

---

## Performance & Latency Optimizations

- **Reusable cached resources (`@st.cache_resource`):** Local `all-MiniLM-L6-v2` embeddings (`batch_size=32`, cold init ~30.5s once per process) and Gemini clients (`timeout=30s`, `max_retries=2`, task-specific `max_output_tokens`) are reused across reruns.
- **Per-document SHA-256 deduplication & incremental FAISS indexing:** Unchanged uploads skip parsing, splitting, and embedding; newly added study notes are appended via `vector_store.add_documents(...)` instead of rebuilding the entire index.
- **Fewer LLM API calls:** Deterministic Python prioritization cuts roadmap generation from `2 → 1` call; small multi-category question sets (`≤ 6`) run in `1` combined call (`3 → 1`); fixed query rewriting eliminates false-positive rewrite calls on standalone short questions (`5/5 → 0/5`).
- **Leaner prompts & retrieval:** Tighter templates (`-53.8%` chars), default `900 / 120` chunking, Jaccard near-duplicate filtering, query-aware resume/JD summaries, and `4,500`-char total RAG context cap.
- **Token streaming & diagnostics:** Study Chat streams progressively via `st.write_stream` with real Time To First Token (`TTFT`) and a collapsed **Performance diagnostics** expander in the sidebar.

### Measured Offline Benchmarks (`PrepSync AI` local `venv`, CPU)

| Operation | Previous | Optimized | Improvement |
|-----------|----------|-----------|-------------|
| Prompt template total size (11 templates) | `8,970 chars` | `4,142 chars` | **−53.8%** |
| False-positive follow-up rewrite triggers | `5 / 5` standalone | `0 / 5` standalone | **−100%** |
| Roadmap generation LLM calls | `2` sequential | `1` call | **−50.0%** |
| Balanced 6-question set LLM calls | `3` calls | `1` call | **−66.7%** |
| Adding 1 study doc to 3 existing docs (FAISS) | `598.2 ms` full rebuild (20 chunks) | `160.3 ms` incremental (+6 chunks) | **−73.2%** |
| `embed_documents` per chunk (local MiniLM) | `31.4 ms/chunk` (`627.9 ms` / 20) | `25.1 ms/chunk` (`601.8 ms` / 24, `batch_size=32`) | **−20.1% / chunk** |
| Real FAISS retrieval (`top_k=4`) | `9.7 ms` | `7.8 ms` (with dedup) | **−19.6%** |
| Live Gemini API latency & streaming TTFT | *Not benchmarked offline* | *Requires live API network* | — |

---

## Privacy & Security

- Uploaded resumes and study notes stay isolated in the active Streamlit session and are not saved permanently by default.
- Temporary files created for PDF/TXT parsing are deleted immediately inside `finally` blocks.
- Emails, phone numbers, and common personal profile URLs are automatically redacted before resume text is sent to Gemini.
- Uploaded content is wrapped in XML tags and treated as untrusted reference data to resist prompt injection.
- `.env`, local FAISS indexes, and generated reports are excluded via `.gitignore`.
- All sample files in `sample_data/` are completely fictional.

---

## Known Limitations

- In-memory FAISS index resets when the session closes or the app restarts.
- Scanned/image-only PDFs without embedded text require OCR (not included).
- No multi-user authentication or persistent database (kept intentionally simple for local use).
- Skill coverage measures documented evidence only — not ATS ranking or selection probability.

## Future Enhancements

- Hybrid retrieval (BM25 keyword + dense vector search) with reranking.
- Persistent per-project workspace storage with user consent.
- OCR support for scanned resumes and handwritten notes.
- Automated RAG faithfulness and relevance evaluation.

---

## Resume Description

- **PrepSync AI — RAG-Based Personalized Placement Preparation Assistant** (`Python, LangChain, Google Gemini, Pydantic, FAISS, Hugging Face, Streamlit`): Architected a modular placement-prep platform using `RunnableParallel` structured extraction, deterministic skill-coverage scoring, time-capped sequential study roadmaps, and a session-isolated FAISS RAG assistant with verifiable source citations.
