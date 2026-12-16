import json
import math
import pickle
from pathlib import Path
from langchain_ollama import ChatOllama, OllamaEmbeddings

INDEX_FILE = Path("data/vector_index.pkl")
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"


def load_vector_index(index_file=INDEX_FILE):
    index_path = Path(index_file)
    if not index_path.exists():
        raise FileNotFoundError(
            f"Vector index not found at {index_path}. Run 'python build_index.py' first."
        )
    with open(index_path, "rb") as f:
        return pickle.load(f)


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


def verify_prescription(diagnosis, prescribed_drug, index_file=INDEX_FILE, top_k=4):
    index_data = load_vector_index(index_file)
    embedder = OllamaEmbeddings(model=EMBED_MODEL)

    search_query = (
        f"WHO AWaRe antibiotic guideline for {diagnosis} "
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

    prompt = f"""You are MedRAG, an offline clinical prescription verification assistant.
Evaluate the prescription strictly using ONLY the WHO AWaRe Antibiotic Book excerpts below.
Do not invent guidelines outside the provided context.

Diagnosis: {diagnosis}
Prescribed Medicine: {prescribed_drug}

WHO AWaRe Context:
{context_text}

Return ONLY a valid JSON object with these exact four keys:
{{
  "verdict": "Safe" or "Caution" or "Mismatch",
  "explanation": "2-3 concise sentences explaining whether the drug matches WHO first-line (Access) or second-line (Watch/Reserve) guidance for this diagnosis.",
  "page_num": <integer page number from one of the [Page X] headers above>,
  "exact_sentence": "A short verbatim 5-to-12-word phrase copied WORD-FOR-WORD from that exact page in the context above that supports your verdict."
}}"""

    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0,
        format="json",
    )
    response = llm.invoke(prompt)

    fallback_page = retrieved_pages[0] if retrieved_pages else 1
    fallback_phrase = prescribed_drug.split()[0] if prescribed_drug.strip() else diagnosis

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

    return {
        "verdict": str(data.get("verdict", "Caution")).strip(),
        "explanation": str(data.get("explanation", "")).strip(),
        "page_num": page_num,
        "exact_sentence": exact_sentence,
        "retrieved_pages": sorted(set(retrieved_pages)),
    }


if __name__ == "__main__":
    sample_diagnosis = "Community-acquired pneumonia"
    sample_drug = "Amoxicillin 500mg"

    print(f"Testing MedRAG locally for: {sample_diagnosis} | {sample_drug}\n")
    result = verify_prescription(sample_diagnosis, sample_drug)
    print(json.dumps(result, indent=2))
