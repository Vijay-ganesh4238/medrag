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