![MedRAG Offline Demo](assets/demo.png)
# MedRAG: 100% Offline Multimodal Clinical Prescription Verifier

![MedRAG Offline Demo](assets/demo.png)

MedRAG is a local, privacy-first clinical decision support system that verifies antibiotic prescriptions against the **WHO AWaRe Antibiotic Book** with zero internet connectivity (Airplane Mode compatible on Windows 11).

## Architecture
- **Chest X-Ray Vision (`src/vision_model.py`):** Offline DenseNet-121 (`torchxrayvision`) multi-pathology classifier predicting clinical findings directly from chest X-rays.
- **Prescription OCR (`src/ocr_engine.py`):** OpenCV preprocessing + EasyOCR text extraction + local `llama3.2` structured parsing to auto-fill medicine, dosage, and diagnosis.
- **Offline RAG Engine (`build_index.py`, `src/rag_engine.py`):** Local `nomic-embed-text` embeddings with a pure-NumPy cosine similarity index (avoiding Windows DLL restrictions on FAISS) and Adult/Child WHO dosage filtering via Ollama (`llama3.2`).
- **Verifiable PDF Evidence (`src/pdf_highlighter.py`):** Highlights the exact supporting WHO guideline phrase directly on the cited textbook page using PyMuPDF.
- **Dashboard (`app.py`):** Two-column Streamlit interface running locally on `localhost:8501`.

## Local Setup (Windows 11)
1. **Pull local Ollama models (one-time download):**
~~~powershell
ollama pull nomic-embed-text
ollama pull llama3.2
~~~

2. **Create a virtual environment and install dependencies:**
~~~powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

3. **Add the WHO AWaRe PDF and build the offline vector index:**
   - Download the [WHO AWaRe Antibiotic Book PDF](https://www.who.int/publications/i/item/9789240062382) and save it to `data/who_pdfs/who_aware.pdf`.
   - Build the local vector index:
~~~powershell
python build_index.py
~~~

4. **Run MedRAG locally (works in Airplane Mode after initial model downloads):**
~~~powershell
python -m streamlit run app.py
~~~


## Offline Benchmark Results (`eval.py`)
- **Verdict Accuracy:** 6/6 (100.0%) using local 3B `llama3.2` + deterministic viral-infection clinical guardrail
- **Average Offline Latency:** 5.2s overall (3.9s warm steady-state after initial model load)

| Group | Diagnosis | Prescribed Medicine | Verdict | WHO Page | Latency | Result |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Adult | Mild community-acquired pneumonia | Amoxicillin 1g every 8 hours | Safe | p.176 | 11.8s | PASS |
| Child | Mild community-acquired pneumonia (12 kg child) | Amoxicillin 500mg every 12 hours | Safe | p.177 | 3.8s | PASS |
| Adult | Uncomplicated lower urinary tract infection | Nitrofurantoin 100mg every 12 hours | Safe | p.305 | 4.0s | PASS |
| Adult | Mild acute bronchitis | Meropenem 1g every 8 hours | Mismatch | p.51 | 3.9s | PASS |
| Adult | Acute viral pharyngitis | Azithromycin 500mg once daily | Mismatch | p.74 | 3.3s | PASS |
| Adult | Mild uncomplicated cellulitis | Colistin 150mg IV | Mismatch | p.650 | 4.5s | PASS |