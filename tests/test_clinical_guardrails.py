from fastapi.testclient import TestClient
import api
from src.clinical_guardrails import apply_clinical_guardrails

client = TestClient(api.app)


def test_warfarin_ciprofloxacin_ddi_overrides_safe():
    base = {
        "verdict": "Safe",
        "explanation": "Matches guideline.",
        "page_num": 120,
        "exact_sentence": "Ciprofloxacin",
        "retrieved_pages": [120],
        "guardrail_triggered": None,
        "weight_band": None,
    }
    res = apply_clinical_guardrails(
        base,
        prescribed_drug="Ciprofloxacin 500mg every 12 hours",
        current_medications="Warfarin 5mg daily",
    )
    assert res["verdict"] == "Mismatch"
    assert "ddi_warfarin_bleeding" in res["guardrail_triggered"]
    assert len(res["safety_alerts"]) == 1


def test_nitrofurantoin_low_egfr_contraindication():
    base = {
        "verdict": "Safe",
        "explanation": "First-choice Access therapy for lower UTI.",
        "page_num": 210,
        "exact_sentence": "Nitrofurantoin",
        "retrieved_pages": [210],
        "guardrail_triggered": None,
        "weight_band": None,
    }
    res = apply_clinical_guardrails(
        base,
        prescribed_drug="Nitrofurantoin 100mg every 12 hours",
        egfr=22.0,
    )
    assert res["verdict"] == "Mismatch"
    assert "renal_contraindication" in res["guardrail_triggered"]


def test_verify_endpoint_applies_ddi_and_renal(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DB_PATH", tmp_path / "ddi_test.db")
    monkeypatch.setattr(
        api,
        "verify_prescription",
        lambda **kwargs: {
            "verdict": "Safe",
            "explanation": "Guideline match.",
            "page_num": 210,
            "exact_sentence": "Nitrofurantoin",
            "retrieved_pages": [210],
            "guardrail_triggered": None,
            "weight_band": None,
        },
    )
    res = client.post(
        "/verify",
        json={
            "diagnosis": "Uncomplicated lower UTI",
            "prescribed_drug": "Nitrofurantoin 100mg every 12 hours",
            "patient_group": "Adult",
            "egfr": 22.0,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["verdict"] == "Mismatch"
    assert "renal_contraindication" in body["guardrail_triggered"]
