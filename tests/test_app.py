"""
test_app.py — Flask endpoint'leri için birim testleri
---------------------------------------------------------
Gerçek Foundry Local modellerini yüklemeden (embed/answer/get_top_chunks
fonksiyonları monkeypatch ile sahteleştirilerek) /ask ve /health
endpoint'lerinin davranışını test eder.
"""

import pytest

import app as app_module


@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        yield c


def test_ask_with_empty_question_returns_400(client):
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 400
    body = resp.get_json()
    assert body["success"] is False


def test_ask_with_missing_body_returns_400(client):
    resp = client.post("/ask", json={})
    assert resp.status_code == 400


def test_ask_happy_path_returns_answer_and_sources(client, monkeypatch):
    monkeypatch.setattr(app_module.rag_engine, "embed", lambda text: [1.0, 0.0])
    monkeypatch.setattr(
        app_module,
        "get_top_chunks",
        lambda query_embedding, top_k=1: [
            {"question": "What to do for a burn?", "answer": "Cool it with water.", "source": "s1", "score": 0.91}
        ],
    )
    monkeypatch.setattr(
        app_module.rag_engine, "answer", lambda question, chunks: "Cool the burn with running water."
    )

    resp = client.post("/ask", json={"question": "What to do for a burn?"})
    assert resp.status_code == 200

    body = resp.get_json()
    assert body["success"] is True
    assert body["answer"] == "Cool the burn with running water."
    assert len(body["sources"]) == 1
    assert body["sources"][0]["score"] == 91.0


def test_ask_filters_low_score_sources(client, monkeypatch):
    monkeypatch.setattr(app_module.rag_engine, "embed", lambda text: [1.0, 0.0])
    monkeypatch.setattr(
        app_module,
        "get_top_chunks",
        lambda query_embedding, top_k=1: [
            {"question": "Q", "answer": "A", "source": "s1", "score": 0.10}
        ],
    )
    monkeypatch.setattr(app_module.rag_engine, "answer", lambda question, chunks: "Bilmiyorum.")

    resp = client.post("/ask", json={"question": "irrelevant question"})
    body = resp.get_json()
    assert body["success"] is True
    assert body["sources"] == []  # 0.35 eşiğinin altında olduğu için gösterilmemeli


def test_ask_missing_db_returns_503(client, monkeypatch):
    def raise_not_found(text):
        raise FileNotFoundError("Veritabanı bulunamadı")

    monkeypatch.setattr(app_module.rag_engine, "embed", raise_not_found)

    resp = client.post("/ask", json={"question": "Merhaba"})
    assert resp.status_code == 503
    assert resp.get_json()["success"] is False


def test_ask_unexpected_error_returns_500(client, monkeypatch):
    def raise_generic(text):
        raise RuntimeError("boom")

    monkeypatch.setattr(app_module.rag_engine, "embed", raise_generic)

    resp = client.post("/ask", json={"question": "Merhaba"})
    assert resp.status_code == 500
    assert resp.get_json()["success"] is False


def test_health_endpoint(client, monkeypatch):
    monkeypatch.setattr(app_module, "get_db_stats", lambda: {"count": 5, "exists": True})
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "ok"
    assert body["database"] == {"count": 5, "exists": True}
