import json
import math
import pickle
from pathlib import Path
from langchain_ollama import ChatOllama, OllamaEmbeddings

INDEX_FILE = Path("data/vector_index.pkl")
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"
_INDEX_CACHE = None


def load_vector_index(index_file=INDEX_FILE):
    global _INDEX_CACHE
    index_path = Path(index_file)
    if _INDEX_CACHE is not None and index_path == INDEX_FILE:
        return _INDEX_CACHE

    if not index_path.exists():
        raise FileNotFoundError(
            f"Vector index not found at {index_path}. Run build_index.py first."
        )
    with open(index_path, "rb") as f:
        data = pickle.load(f)

    if index_path == INDEX_FILE:
        _INDEX_CACHE = data
    return data


def cosine_search(query_vec, index_data, top_k=4):
    norm = math.sqrt(sum(x * x for x in query_vec))
    q = [x / norm for x in query_vec] if norm > 0 else query_vec

    chunks = index_data["chunks"]
    vectors = index_data["vectors"]

    try:
        import numpy as np
        mat = np.asarray(vectors, dtype=np.float32)
        q_arr = np.asarray(q, dtype=np.float32)
        scores = mat @ q_arr
        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [chunks[int(i)] for i in top_indices]
    except Exception:
        scored = []
        for idx, vec in enumerate(vectors):
            score = sum(a * b for a, b in zip(q, vec))
            scored.append((score, idx))
        scored.sort(reverse=True)
        return [chunks[idx] for _, idx in scored[:top_k]]


def verify_prescription(
    diagnosis,
    prescribed_drug,
    patient_group="Adult",
    index_file=INDEX_FILE,
    top_k=4,
):
    index_data = load_vector_index(index_file)
    embedder = OllamaEmbeddings(model=EMBED_MODEL)

    if patient_group.lower() == "adult":
        age_keyword = "adults"
    else:
        age_keyword = "children pediatric weight bands"

    search_query = (
        f"WHO AWaRe antibiotic guideline for {age_keyword} {diagnosis} "
        f"prescribed medicine {prescribed_drug} first-line treatment dosage"
    )
    query_vec = embedder.embed_query(search_query)
    docs = cosine_search(query_vec, index_data, top_k=top_k)

    context_blocks = []
    retrieved_pages = []
    for doc in docs:
        page_num = int(doc["page_num"])
        retrieved_pages.append(page_num)
        clean_text = " ".join(doc["text"].split())
        context_blocks.append(f"[Page {page_num}]\n{clean_text}")

    context_text = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are MedRAG, an offline clinical prescription verifier using ONLY the WHO AWaRe excerpts below.

Patient Group: {patient_group}
Diagnosis: {diagnosis}
Prescribed Medicine: {prescribed_drug}

Follow these STRICT verdict rules:
1. "Safe": The prescribed antibiotic IS recommended as a first-choice (Access) treatment for this diagnosis and patient group in the WHO excerpts, AND its dose/interval matches ANY listed regimen or the patient's weight band (e.g., 12 kg falls in 10-<15 kg; "every 12 hours" equals "q12h"; "every 8 hours" equals "q8h"). Do NOT mark Mismatch just because treatment duration is omitted or other weight bands appear in the same table.
2. "Caution": The antibiotic IS recommended for this diagnosis, OR is a second-choice option, but the prescribed dose/interval differs slightly from the listed WHO dose or requires clinical clarification.
3. "Mismatch": The antibiotic is NOT recommended for this diagnosis (for example, antibiotics given for viral/self-limiting conditions like acute bronchitis or viral pharyngitis, or Watch/Reserve drugs like Meropenem or Colistin given for mild primary-care infections).

WHO AWaRe Context:
{context_text}

Return ONLY valid JSON with these four keys:
{{
  "verdict": "Safe" or "Caution" or "Mismatch",
  "explanation": "2-3 concise sentences explaining your verdict directly from the WHO excerpts.",
  "page_num": <integer page number from one of the [Page X] headers above>,
  "exact_sentence": "A short verbatim 5-to-12-word phrase copied from that page."
}}"""

    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0,
        format="json",
        num_predict=250,
    )
    response = llm.invoke(prompt)

    fallback_page = retrieved_pages[0] if retrieved_pages else 1
    fallback_phrase = (
        prescribed_drug.split()[0] if prescribed_drug.strip() else diagnosis
    )

    try:
        data = json.loads(response.content)
    except json.JSONDecodeError:
        data = {
            "verdict": "Caution",
            "explanation": response.content.strip(),
            "page_num": fallback_page,
            "exact_sentence": fallback_phrase,
        }

    page_num = data.get("page_num", fallback_page)
    try:
        page_num = int(page_num)
    except (TypeError, ValueError):
        page_num = fallback_page

    if retrieved_pages and page_num not in retrieved_pages:
        page_num = fallback_page

    exact_sentence = str(data.get("exact_sentence", "")).strip() or fallback_phrase
    verdict = str(data.get("verdict", "Caution")).strip()
    explanation = str(data.get("explanation", "")).strip()

    if "viral" in diagnosis.lower() and verdict.lower() == "safe":
        verdict = "Mismatch"
        explanation = (
            "Antibiotics are not indicated for viral infections per WHO AWaRe guidance. "
            + explanation
        )

    return {
        "verdict": verdict,
        "explanation": explanation,
        "page_num": page_num,
        "exact_sentence": exact_sentence,
        "retrieved_pages": sorted(set(retrieved_pages)),
    }

    return {
        "verdict": str(data.get("verdict", "Caution")).strip(),
        "explanation": str(data.get("explanation", "")).strip(),
        "page_num": page_num,
        "exact_sentence": exact_sentence,
        "retrieved_pages": sorted(set(retrieved_pages)),
    }


if __name__ == "__main__":
    sample_diagnosis = "Mild community-acquired pneumonia"
    sample_drug = "Amoxicillin 1g every 8 hours"
    print(f"Testing MedRAG (Adult): {sample_diagnosis} | {sample_drug}\n")
    result = verify_prescription(sample_diagnosis, sample_drug, patient_group="Adult")
    print(json.dumps(result, indent=2))
    