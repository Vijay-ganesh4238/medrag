from src.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion

CORPUS = [
    "Uncomplicated lower urinary tract infection: Nitrofurantoin 100mg oral every 12 hours for 5 days.",
    "Mild community-acquired pneumonia in adults: Amoxicillin 1g oral every 8 hours for 5 days.",
    "Chlamydia trachomatis urogenital infection: Azithromycin 1g oral single dose or Doxycycline.",
]


def test_bm25_ranks_exact_antibiotic_first():
    retriever = HybridRetriever(CORPUS)
    hits = retriever.bm25_search("Nitrofurantoin 100mg lower urinary tract infection", top_k=2)
    assert hits[0] == 0


def test_rrf_boosts_consensus_document():
    fused = reciprocal_rank_fusion([[2, 0, 1], [0, 1]], k=60)
    ranked_ids = [doc_id for doc_id, _ in fused]
    assert ranked_ids[0] == 0
    assert ranked_ids[-1] == 2


def test_hybrid_fuse_rescues_exact_keyword_hit():
    retriever = HybridRetriever(CORPUS)
    fused = retriever.fuse(
        query="Nitrofurantoin urinary tract infection",
        vector_indices=[1, 2],
        top_k=3,
    )
    assert 0 in fused
