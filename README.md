## What's New in v1.2.0
* **3 Deterministic Clinical Safety Guardrails:** Hard-coded verification layers that override local LLM outputs for known drug/class allergy contraindications (Penicillin, Beta-lactam, Sulfa, Macrolide, direct drug match), viral/self-limiting infections, and WHO Watch/Reserve antibiotic misuse in mild primary-care cases.
* **Pediatric WHO Weight-Band Mapping:** Automatic conversion of pediatric weight (kg) into official WHO AWaRe dosing bands for retrieval and prompt grounding.
* **2-Page Printable PDF Reports & CSV Audit Export:** Pure-Python `fpdf2` clinical reports embedding the yellow-highlighted WHO AWaRe evidence page, plus one-click CSV export of the local SQLite verification log.
* **Offline `pytest` Suite & CI:** Automated unit tests covering guardrails, vector search, SQLite logging, and report exports (`pytest -v`).

## Clinical Benchmark (`v1.2.0` — 20 Cases, 100% Local)
* **Overall Accuracy:** 20/20 (**100.0%**)
* **Warm Steady-State Latency:** **3.72s** per verification (average 4.17s including cold start)

| Clinical Category | Passed | Accuracy |
| :--- | :---: | :---: |
| Adult First-Line Access | 4/4 | 100.0% |
| Pediatric WHO Weight-Band | 3/3 | 100.0% |
| Viral Infection Guardrail | 4/4 | 100.0% |
| Allergy Contraindication Guardrail | 6/6 | 100.0% |
| WHO Watch/Reserve Stewardship | 3/3 | 100.0% |

## v1.3.0 Highlights
- **FastAPI Backend (`api.py`):** `/health`, `/verify`, `/evidence/image`, `/report/pdf`, `/history`, and `/history/csv` with Swagger UI (`/docs`).
- **Clinical Guardrails v2 (`src/clinical_guardrails.py`):** Deterministic Drug-Drug Interaction (DDI) and Renal (`eGFR`) overrides.
- **Docker Compose (`python:3.12-slim`):** Containerized `medrag-api` (`:8000`) and Streamlit `medrag-ui` (`:8501`).
## v1.4.0 Highlights & Benchmark
- **Hybrid Retrieval (`src/hybrid_retriever.py`, `src/rag_engine.py`):** Combines `BM25Okapi` keyword matching with `nomic-embed-text` dense embeddings via Reciprocal Rank Fusion ($k=60$).
- **Automated Clinical Benchmark (`eval.py`):** Evaluates Access first-choice therapy, pediatric weight bands, viral stewardship, allergy cross-reactivity, and WHO Watch/Reserve misuse (`python eval.py --compare`).

| Retrieval Mode | Passed | Accuracy | Avg Latency | Max Latency |
| :--- | :---: | :---: | :---: | :---: |
| `hybrid` (BM25 + Vector RRF) | 8/8 | **100.0%** | 3.0s | 4.05s |
| `vector` (Cosine Only) | 8/8 | **100.0%** | 3.31s | 3.93s |