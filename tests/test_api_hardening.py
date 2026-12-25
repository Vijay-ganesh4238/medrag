from fastapi import FastAPI
from fastapi.testclient import TestClient
import api
from src.api_hardening import attach_api_hardening


def _build_test_app() -> FastAPI:
    test_app = FastAPI()
    attach_api_hardening(test_app)

    @test_app.get("/health")
    def health():
        return {"ok": True}

    @test_app.get("/protected")
    def protected():
        return {"status": "allowed"}

    return test_app


def test_headers_present_when_auth_disabled(monkeypatch):
    monkeypatch.delenv("MEDRAG_API_KEY", raising=False)
    client = TestClient(_build_test_app())
    res = client.get("/protected")
    assert res.status_code == 200
    assert "X-Process-Time" in res.headers
    assert float(res.headers["X-Process-Time"]) >= 0.0
    assert "X-Request-ID" in res.headers


def test_auth_rejects_missing_or_wrong_key(monkeypatch):
    monkeypatch.setenv("MEDRAG_API_KEY", "medrag-secret-2026")
    client = TestClient(_build_test_app())
    assert client.get("/protected").status_code == 401
    assert client.get("/protected", headers={"X-API-Key": "wrong"}).status_code == 401


def test_auth_allows_valid_key_and_echoes_request_id(monkeypatch):
    monkeypatch.setenv("MEDRAG_API_KEY", "medrag-secret-2026")
    client = TestClient(_build_test_app())
    res = client.get(
        "/protected",
        headers={"X-API-Key": "medrag-secret-2026", "X-Request-ID": "req-test-01"},
    )
    assert res.status_code == 200
    assert res.headers["X-Request-ID"] == "req-test-01"


def test_public_health_bypasses_auth(monkeypatch):
    monkeypatch.setenv("MEDRAG_API_KEY", "medrag-secret-2026")
    client = TestClient(_build_test_app())
    assert client.get("/health").status_code == 200


def test_real_medrag_api_has_hardening_headers(monkeypatch):
    monkeypatch.delenv("MEDRAG_API_KEY", raising=False)
    client = TestClient(api.app)
    res = client.get("/health")
    assert res.status_code == 200
    assert "X-Process-Time" in res.headers
    assert "X-Request-ID" in res.headers
