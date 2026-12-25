import eval as eval_mod


def test_benchmark_has_20_unique_cases():
    ids = [c["id"] for c in eval_mod.BENCHMARK_CASES]
    assert len(ids) == 20
    assert len(set(ids)) == 20


def test_guardrail_matcher_supports_single_and_compound_codes():
    assert eval_mod._guardrail_matches(None, None)
    assert eval_mod._guardrail_matches("ddi_warfarin_bleeding", "ddi_warfarin_bleeding")
    assert eval_mod._guardrail_matches(
        ["allergy_contraindication", "ddi_methotrexate_toxicity"],
        "allergy_contraindication, ddi_methotrexate_toxicity",
    )
    assert not eval_mod._guardrail_matches(
        ["allergy_contraindication", "ddi_methotrexate_toxicity"],
        "allergy_contraindication",
    )


def test_eval_suite_applies_ddi_renal_and_compound_guardrails(monkeypatch):
    def fake_verify(diagnosis, prescribed_drug, patient_group="Adult", top_k=4, allergies="", weight_kg=None, use_hybrid=True):
        diag_l = diagnosis.lower()
        drug_l = prescribed_drug.lower()
        if "penicillin" in allergies.lower() and "amoxicillin" in drug_l:
            return {
                "verdict": "Mismatch",
                "explanation": "Penicillin allergy.",
                "page_num": 120,
                "exact_sentence": "Avoid penicillins.",
                "retrieved_pages": [120],
                "guardrail_triggered": "allergy_contraindication",
            }
        if "vancomycin" in drug_l or "meropenem" in drug_l:
            return {
                "verdict": "Mismatch",
                "explanation": "Watch/Reserve misuse.",
                "page_num": 200,
                "exact_sentence": "Reserve for severe infections.",
                "retrieved_pages": [200],
                "guardrail_triggered": "watch_reserve_misuse",
            }
        if "viral" in diag_l:
            return {
                "verdict": "Mismatch",
                "explanation": "Viral infection does not need antibiotics.",
                "page_num": 80,
                "exact_sentence": "Antibiotics not indicated.",
                "retrieved_pages": [80],
                "guardrail_triggered": "viral_infection",
            }
        return {
            "verdict": "Safe",
            "explanation": "Matches WHO AWaRe guidance.",
            "page_num": 100,
            "exact_sentence": "First choice.",
            "retrieved_pages": [100],
            "guardrail_triggered": None,
        }

    monkeypatch.setattr(eval_mod, "verify_prescription", fake_verify)
    summary = eval_mod.run_suite(use_hybrid=True, top_k=4)
    assert summary["passed"] == 20
    assert summary["total"] == 20
    assert summary["accuracy_pct"] == 100.0
    assert "DDI Guardrail" in summary["category_breakdown"]
    assert "Renal eGFR Guardrail" in summary["category_breakdown"]
    assert "Compound Guardrail" in summary["category_breakdown"]
