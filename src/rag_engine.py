import os
import json
import math
import pickle
import re
import time
from pathlib import Path
from langchain_ollama import ChatOllama, OllamaEmbeddings

try:
    from src.hybrid_retriever import HybridRetriever
except ImportError:
    from hybrid_retriever import HybridRetriever

INDEX_FILE = Path("data/vector_index.pkl")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"
_INDEX_CACHE = None
_HYBRID_CACHE = {"key": None, "retriever": None}

ALLERGY_CLASS_MAP = {
    "penicillin": [
        "amoxicillin",
        "ampicillin",
        "penicillin",
        "benzylpenicillin",
        "phenoxymethylpenicillin",
        "cloxacillin",
        "flucloxacillin",
        "piperacillin",
        "co-amoxiclav",
        "amoxicillin-clavulanic",
        "augmentin",
    ],
    "beta-lactam": [
        "amoxicillin",
        "ampicillin",
        "penicillin",
        "benzylpenicillin",
        "phenoxymethylpenicillin",
        "cloxacillin",
        "flucloxacillin",
        "piperacillin",
        "co-amoxiclav",
        "amoxicillin-clavulanic",
        "augmentin",
        "cephalexin",
        "cefalexin",
        "ceftriaxone",
        "cefotaxime",
        "cefazolin",
        "cefuroxime",
        "cefixime",
        "ceftazidime",
        "cefepime",
        "meropenem",
    ],
    "cephalosporin": [
        "cephalexin",
        "cefalexin",
        "ceftriaxone",
        "cefotaxime",
        "cefazolin",
        "cefuroxime",
        "cefixime",
        "ceftazidime",
        "cefepime",
    ],
    "macrolide": [
        "azithromycin",
        "clarithromycin",
        "erythromycin",
    ],
    "sulfa": [
        "sulfamethoxazole",
        "trimethoprim-sulfamethoxazole",
        "co-trimoxazole",
        "cotrimoxazole",
        "sulfadiazine",
    ],
    "sulfonamide": [
        "sulfamethoxazole",
        "trimethoprim-sulfamethoxazole",
        "co-trimoxazole",
        "cotrimoxazole",
        "sulfadiazine",
    ],
    "fluoroquinolone": [
        "ciprofloxacin",
        "levofloxacin",
        "moxifloxacin",
        "ofloxacin",
    ],
    "quinolone": [
        "ciprofloxacin",
        "levofloxacin",
        "moxifloxacin",
        "ofloxacin",
    ],
    "tetracycline": [
        "doxycycline",
        "tetracycline",
        "minocycline",
    ],
    "nitroimidazole": [
        "metronidazole",
        "tinidazole",
    ],
    "glycopeptide": [
        "vancomycin",
        "teicoplanin",
    ],
    "aminoglycoside": [
        "gentamicin",
        "amikacin",
        "streptomycin",
    ],
}

RESTRICTED_HOSPITAL_DRUGS = {
    # WHO Reserve antibiotics
    "colistin": "Reserve",
    "polymyxin": "Reserve",
    "linezolid": "Reserve",
    "tigecycline": "Reserve",
    "daptomycin": "Reserve",
    "ceftazidime-avibactam": "Reserve",
    "meropenem-vaborbactam": "Reserve",
    "aztreonam": "Reserve",
    # Hospital-only broad-spectrum / parenteral Watch antibiotics
    "meropenem": "Watch (Hospital-Only)",
    "imipenem": "Watch (Hospital-Only)",
    "ertapenem": "Watch (Hospital-Only)",
    "vancomycin": "Watch (Hospital-Only)",
    "teicoplanin": "Watch (Hospital-Only)",
    "piperacillin-tazobactam": "Watch (Hospital-Only)",
    "cefepime": "Watch (Hospital-Only)",
}

_PRIMARY_CARE_MILD_RE = re.compile(
    r"\b(mild|uncomplicated|cystitis|lower urinary tract|sinusitis|otitis media|pharyngitis|bronchitis|impetigo|tonsillitis)\b"
)
_SEVERE_EXCLUSION_RE = re.compile(
    r"\b(severe|sepsis|septic|meningitis|hospital-acquired|nosocomial|mrsa|icu|bacteremia|endocarditis|pyelonephritis|complicated|necrotizing)\b"
)

_NO_ALLERGY_VALUES = {"", "none", "nil", "n/a", "na", "no", "nkda", "no known allergies"}
_GENERIC_ALLERGY_WORDS = {"allergy", "allergic", "severe", "mild", "drug", "antibiotic", "reaction"}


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


def get_hybrid_retriever(index_data):
    key = id(index_data)
    if _HYBRID_CACHE["key"] == key and _HYBRID_CACHE["retriever"] is not None:
        return _HYBRID_CACHE["retriever"]

    texts = [chunk.get("text", "") for chunk in index_data.get("chunks", [])]
    retriever = HybridRetriever(texts)
    _HYBRID_CACHE["key"] = key
    _HYBRID_CACHE["retriever"] = retriever
    return retriever


def cosine_search_indices(query_vec, index_data, top_k=4):
    vectors = index_data.get("vectors", [])
    if not vectors or top_k <= 0:
        return []

    norm = math.sqrt(sum(x * x for x in query_vec))
    q = [x / norm for x in query_vec] if norm > 0 else query_vec
    k = min(top_k, len(vectors))

    try:
        import numpy as np
        mat = np.asarray(vectors, dtype=np.float32)
        q_arr = np.asarray(q, dtype=np.float32)
        scores = mat @ q_arr
        top_indices = np.argsort(scores)[-k:][::-1]
        return [int(i) for i in top_indices]
    except Exception:
        scored = []
        for idx, vec in enumerate(vectors):
            score = sum(a * b for a, b in zip(q, vec))
            scored.append((score, idx))
        scored.sort(reverse=True)
        return [idx for _, idx in scored[:k]]


def cosine_search(query_vec, index_data, top_k=4):
    chunks = index_data.get("chunks", [])
    return [chunks[i] for i in cosine_search_indices(query_vec, index_data, top_k=top_k)]


def hybrid_search(query_text, query_vec, index_data, top_k=4, candidate_k=12):
    chunks = index_data.get("chunks", [])
    if not chunks or top_k <= 0:
        return []

    pool_k = min(max(candidate_k, top_k * 3), len(chunks))
    vector_indices = cosine_search_indices(query_vec, index_data, top_k=pool_k)
    retriever = get_hybrid_retriever(index_data)
    fused_indices = retriever.fuse(
        query=query_text,
        vector_indices=vector_indices,
        top_k=min(top_k, len(chunks)),
        bm25_k=pool_k,
    )
    return [chunks[i] for i in fused_indices]


def get_who_weight_band(weight_kg):
    if weight_kg is None:
        return None
    try:
        weight = float(weight_kg)
    except (TypeError, ValueError):
        return None
    if weight <= 0:
        return None

    if weight < 3:
        return "<3 kg"
    if weight < 6:
        return "3-<6 kg"
    if weight < 10:
        return "6-<10 kg"
    if weight < 15:
        return "10-<15 kg"
    if weight < 20:
        return "15-<20 kg"
    if weight < 30:
        return "20-<30 kg"
    return ">=30 kg (adult-equivalent band)"


def check_allergy_contraindication(prescribed_drug, allergies):
    if not allergies or not prescribed_drug:
        return None

    cleaned = str(allergies).strip().lower()
    if cleaned in _NO_ALLERGY_VALUES:
        return None

    drug_lower = str(prescribed_drug).strip().lower()
    allergy_items = [
        part.strip()
        for part in re.split(r"[,;/]|\band\b", cleaned)
        if part.strip() and part.strip() not in _NO_ALLERGY_VALUES
    ]

    for item in allergy_items:
        for allergy_class, class_drugs in ALLERGY_CLASS_MAP.items():
            if allergy_class in item:
                for drug in class_drugs:
                    if re.search(rf"\b{re.escape(drug)}\b", drug_lower):
                        return {
                            "allergy": item,
                            "matched_class": allergy_class,
                            "matched_drug": drug,
                        }

        words = [
            w for w in re.findall(r"[a-z0-9-]+", item)
            if len(w) >= 4 and w not in _GENERIC_ALLERGY_WORDS
        ]
        for word in words:
            if re.search(rf"\b{re.escape(word)}\b", drug_lower):
                return {
                    "allergy": item,
                    "matched_class": "direct match",
                    "matched_drug": word,
                }

    return None


def check_watch_reserve_misuse(diagnosis, prescribed_drug):
    if not diagnosis or not prescribed_drug:
        return None

    diag_lower = str(diagnosis).strip().lower()
    drug_lower = str(prescribed_drug).strip().lower()

    if _SEVERE_EXCLUSION_RE.search(diag_lower):
        return None
    if not _PRIMARY_CARE_MILD_RE.search(diag_lower):
        return None

    for drug, category in RESTRICTED_HOSPITAL_DRUGS.items():
        if re.search(rf"\b{re.escape(drug)}\b", drug_lower):
            return {"drug": drug, "category": category}
    return None


def _call_with_retry(fn, retries=3, delay=2.0):
    last_err = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as err:
            last_err = err
            if attempt < retries - 1:
                time.sleep(delay)
    raise last_err


def verify_prescription(
    diagnosis,
    prescribed_drug,
    patient_group="Adult",
    index_file=INDEX_FILE,
    top_k=4,
    allergies="",
    weight_kg=None,
    use_hybrid=True,
):
    index_data = load_vector_index(index_file)
    embedder = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)

    allergy_text = str(allergies or "").strip()
    has_allergy = allergy_text.lower() not in _NO_ALLERGY_VALUES
    weight_band = get_who_weight_band(weight_kg)

    if patient_group.lower() == "adult":
        age_keyword = "adults"
    else:
        age_keyword = "children pediatric weight bands"
        if weight_band:
            age_keyword += f" {weight_band}"

    allergy_keyword = f" second-choice alternative {allergy_text} allergy" if has_allergy else ""

    search_query = (
        f"WHO AWaRe antibiotic guideline for {age_keyword} {diagnosis} "
        f"prescribed medicine {prescribed_drug} first-line treatment dosage{allergy_keyword}"
    )
    bm25_query = f"{diagnosis} {prescribed_drug} {age_keyword} {allergy_text}".strip()

    query_vec = _call_with_retry(lambda: embedder.embed_query(search_query))
    if use_hybrid:
        docs = hybrid_search(bm25_query, query_vec, index_data, top_k=top_k)
    else:
        docs = cosine_search(query_vec, index_data, top_k=top_k)

    context_blocks = []
    retrieved_pages = []
    for doc in docs:
        page_num = int(doc["page_num"])
        retrieved_pages.append(page_num)
        clean_text = " ".join(doc["text"].split())
        context_blocks.append(f"[Page {page_num}]\n{clean_text}")

    context_text = "\n\n---\n\n".join(context_blocks)

    weight_line = (
        f"Patient Weight: {float(weight_kg):g} kg (WHO weight band: {weight_band})"
        if weight_band
        else "Patient Weight: Not specified"
    )
    allergy_line = f"Known Allergies: {allergy_text}" if has_allergy else "Known Allergies: None reported"

    prompt = f"""You are MedRAG, an offline clinical prescription verifier using ONLY the WHO AWaRe excerpts below.

Patient Group: {patient_group}
{weight_line}
{allergy_line}
Diagnosis: {diagnosis}
Prescribed Medicine: {prescribed_drug}

Follow these STRICT verdict rules:
1. "Safe": The prescribed antibiotic IS recommended as a first-choice (Access) treatment for this diagnosis and patient group in the WHO excerpts, has NO conflict with the patient's known allergies, AND its dose/interval matches ANY listed regimen or the patient's weight band (e.g., 12 kg falls in 10-<15 kg; "every 12 hours" equals "q12h"; "every 8 hours" equals "q8h"). Do NOT mark Mismatch just because treatment duration is omitted or other weight bands appear in the same table.
2. "Caution": The antibiotic IS recommended for this diagnosis, OR is a second-choice option, has no allergy conflict, but the prescribed dose/interval differs slightly from the listed WHO dose or requires clinical clarification.
3. "Mismatch": The antibiotic is NOT recommended for this diagnosis (for example, antibiotics given for viral/self-limiting conditions like acute bronchitis or viral pharyngitis, Watch/Reserve drugs like Meropenem, Vancomycin, or Colistin given for mild/uncomplicated primary-care infections, OR the prescribed antibiotic conflicts with the patient's known allergies).

WHO AWaRe Context:
{context_text}

Return ONLY valid JSON with these four keys:
{{
  "verdict": "Safe" or "Caution" or "Mismatch",
  "explanation": "2-3 concise sentences explaining your verdict directly from the WHO excerpts (mention safe WHO second-choice alternatives if an allergy conflict exists).",
  "page_num": <integer page number from one of the [Page X] headers above>,
  "exact_sentence": "A short verbatim 5-to-12-word phrase copied from that page."
}}"""

    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        format="json",
        num_predict=250,
    )
    response = _call_with_retry(lambda: llm.invoke(prompt))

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
    guardrail_triggered = None

    # Deterministic Guardrail 1: Viral infections
    if "viral" in diagnosis.lower() and verdict.lower() == "safe":
        verdict = "Mismatch"
        guardrail_triggered = "viral_infection"
        explanation = (
            "Antibiotics are not indicated for viral infections per WHO AWaRe guidance. "
            + explanation
        )

    # Deterministic Guardrail 2: WHO Watch/Reserve misuse in mild primary-care infections
    stewardship_hit = check_watch_reserve_misuse(diagnosis, prescribed_drug)
    if stewardship_hit:
        verdict = "Mismatch"
        guardrail_triggered = "watch_reserve_misuse"
        stewardship_msg = (
            f"WHO AWaRe STEWARDSHIP ALERT: '{stewardship_hit['drug']}' is a WHO "
            f"{stewardship_hit['category']} antibiotic and is not indicated as first-line "
            f"therapy for mild/uncomplicated primary-care infections ({diagnosis}). "
            "Use a WHO Access first-choice antibiotic instead. "
        )
        if not explanation.lower().startswith("who aware stewardship alert"):
            explanation = stewardship_msg + explanation

    # Deterministic Guardrail 3: Known drug/class allergy contraindication (highest priority)
    allergy_hit = check_allergy_contraindication(prescribed_drug, allergy_text)
    if allergy_hit:
        verdict = "Mismatch"
        guardrail_triggered = "allergy_contraindication"
        warning = (
            f"ALLERGY CONTRAINDICATION: Prescribed '{allergy_hit['matched_drug']}' conflicts with "
            f"reported allergy '{allergy_hit['allergy']}' ({allergy_hit['matched_class']}). "
            "Select a safe non-cross-reactive WHO AWaRe alternative. "
        )
        if not explanation.lower().startswith("allergy contraindication"):
            explanation = warning + explanation

    return {
        "verdict": verdict,
        "explanation": explanation,
        "page_num": page_num,
        "exact_sentence": exact_sentence,
        "retrieved_pages": sorted(set(retrieved_pages)),
        "guardrail_triggered": guardrail_triggered,
        "weight_band": weight_band,
        "retrieval_mode": "hybrid" if use_hybrid else "vector",
    }


if __name__ == "__main__":
    print("--- Test 1: Adult CAP (No Allergy) ---")
    r1 = verify_prescription("Mild community-acquired pneumonia", "Amoxicillin 1g every 8 hours", patient_group="Adult")
    print(json.dumps(r1, indent=2))

    print("\n--- Test 2: Allergy Contraindication Guardrail ---")
    r2 = verify_prescription(
        "Mild community-acquired pneumonia",
        "Amoxicillin 500mg every 8 hours",
        patient_group="Adult",
        allergies="Penicillin",
    )
    print(json.dumps(r2, indent=2))

    print("\n--- Test 3: Watch/Reserve Stewardship Guardrail ---")
    r3 = verify_prescription(
        "Uncomplicated lower urinary tract infection",
        "Vancomycin 1g every 12 hours IV",
        patient_group="Adult",
    )
    print(json.dumps(r3, indent=2))