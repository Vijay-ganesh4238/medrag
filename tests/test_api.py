from fastapi.testclient import TestClient
import api

client = TestClient(api.app)


def test_health_endpoint(monkeypatch):
    monkeypatch.setattr(api, "check_ollama_status", lambda: (True, []))
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["ollama_running"] is True
    assert body["missing_models"] == []


def test_verify_history_and_csv(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DB_PATH", tmp_path / "api_test.db")
    monkeypatch.setattr(
        api,
        "verify_prescription",
        lambda **kwargs: {
            "verdict": "Mismatch",
            "explanation": "ALLERGY CONTRAINDICATION: Penicillin conflicts with Amoxicillin.",
            "page_num": 176,
            "exact_sentence": "Amoxicillin first choice",
            "retrieved_pages": [176, 177],
            "guardrail_triggered": "allergy_contraindication",
            "weight_band": "10-<15 kg",
        },
    )

    res = client.post(
        "/verify",
        json={
            "diagnosis": "Mild community-acquired pneumonia",
            "prescribed_drug": "Amoxicillin 500mg every 12 hours",
            "patient_group": "Child",
            "allergies": "Penicillin",
            "weight_kg": 12.0,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["verdict"] == "Mismatch"
    assert data["guardrail_triggered"] == "allergy_contraindication"

    hist = client.get("/history?limit=5")
    assert hist.status_code == 200
    assert len(hist.json()) == 1
    assert hist.json()[0]["verdict"] == "Mismatch"

    csv_res = client.get("/history/csv")
    assert csv_res.status_code == 200
    assert "allergy_contraindication" in csv_res.text


def test_report_pdf_endpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DB_PATH", tmp_path / "api_pdf_test.db")
    monkeypatch.setattr(api, "PDF_PATH", tmp_path / "missing.pdf")
    monkeypatch.setattr(
        api,
        "verify_prescription",
        lambda **kwargs: {
            "verdict": "Safe",
            "explanation": "Matches WHO AWaRe first-choice Access therapy.",
            "page_num": 176,
            "exact_sentence": "Amoxicillin",
            "retrieved_pages": [176],
            "guardrail_triggered": None,
            "weight_band": None,
        },
    )

    res = client.post(
        "/report/pdf",
        json={
            "diagnosis": "Mild community-acquired pneumonia",
            "prescribed_drug": "Amoxicillin 1g every 8 hours",
            "patient_group": "Adult",
        },
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content.startswith(b"%PDF")
