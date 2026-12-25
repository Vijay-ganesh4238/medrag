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
## v2.0.0 Highlights & Benchmark
- **Hybrid Retrieval (`src/hybrid_retriever.py`, `src/rag_engine.py`):** Combines `BM25Okapi` keyword matching with `nomic-embed-text` dense embeddings via Reciprocal Rank Fusion (`k=60`).
- **Deterministic Clinical Guardrails (`app.py`, `api.py`, `src/clinical_guardrails.py`):** Full end-to-end Streamlit UI and FastAPI enforcement for Drug-Drug Interactions (Warfarin, Methotrexate, Statins, Linezolid/SSRIs), Renal Function (`eGFR`) dosing and contraindications, allergy cross-reactivity, viral stewardship, WHO Watch/Reserve misuse, and compound multi-guardrail alerts.
- **FastAPI Production Hardening (`src/api_hardening.py`):** Adds `X-Process-Time` latency headers, `X-Request-ID` audit tracing, structured JSON request logging, and optional `X-API-Key` authentication (enabled via `MEDRAG_API_KEY`).
- **Automated Verification Suite (`pytest`):** **25/25** offline unit, guardrail, hardening, and API integration tests passing in `<1s`.
- **20-Case Clinical Benchmark (`python eval.py --compare`):** Evaluates Access first-choice therapy, pediatric weight bands, viral stewardship, allergies, Watch/Reserve stewardship, DDI rules, renal `eGFR` thresholds, and compound edge cases against local Ollama (`llama3.2`).

### Benchmark Summary (`top_k=4`, `n=20`)

| Retrieval Mode | Passed | Accuracy | Avg Latency | Max Latency |
| :--- | :---: | :---: | :---: | :---: |
| `hybrid` | 20/20 | **100.0%** | 3.82s *(3.44s warm)* | 10.99s *(cold start)* |
| `vector` | 20/20 | **100.0%** | 3.21s | 4.00s |

### Category Breakdown (`hybrid` mode)

| Clinical Category | Passed | Accuracy |
| :--- | :---: | :---: |
| Access First-Choice | 3/3 | **100.0%** |
| Pediatric Weight Band | 1/1 | **100.0%** |
| Viral Stewardship | 2/2 | **100.0%** |
| Allergy Guardrail | 2/2 | **100.0%** |
| Watch/Reserve Guardrail | 2/2 | **100.0%** |
| DDI Guardrail | 4/4 | **100.0%** |
| Renal eGFR Guardrail | 4/4 | **100.0%** |
| Compound Guardrail | 2/2 | **100.0%** |