import math
import pickle
from pathlib import Path
from pypdf import PdfReader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = Path("data/who_aware.pdf")
INDEX_FILE = Path("data/vector_index.pkl")
EMBED_MODEL = "nomic-embed-text"
BATCH_SIZE = 50


def normalize(vec):
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def build_who_index():
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Missing {PDF_PATH}. Place the WHO AWaRe PDF in the data/ folder first."
        )

    print(f"1/3 Loading {PDF_PATH}...")
    reader = PdfReader(str(PDF_PATH))
    print(f"    Loaded {len(reader.pages)} pages.")

    print("2/3 Splitting pages into overlapping chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page_idx, page in enumerate(reader.pages):
        raw_text = (page.extract_text() or "").strip()
        if not raw_text:
            continue
        for piece in splitter.split_text(raw_text):
            chunks.append({
                "page_num": page_idx + 1,
                "text": piece,
            })

    print(f"    Created {len(chunks)} chunks.")

    print(f"3/3 Generating local embeddings with '{EMBED_MODEL}' (no FAISS DLL needed)...")
    embedder = OllamaEmbeddings(model=EMBED_MODEL)
    texts = [c["text"] for c in chunks]
    vectors = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        batch_vecs = embedder.embed_documents(batch)
        vectors.extend(normalize(v) for v in batch_vecs)
        done = min(start + BATCH_SIZE, len(texts))
        print(f"    Embedded {done}/{len(texts)} chunks...")

    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(INDEX_FILE, "wb") as f:
        pickle.dump({"chunks": chunks, "vectors": vectors}, f)

    print(f"Done! Offline vector index saved to {INDEX_FILE.resolve()}")


if __name__ == "__main__":
    build_who_index()
