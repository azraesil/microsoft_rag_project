"""
test_retrieval.py — retrieval.py için birim testleri
-------------------------------------------------------
Foundry Local'e ihtiyaç duymayan saf mantığı test eder:
cosine similarity hesaplaması ve SQLite üzerinden top-k arama.
"""

import json
import sqlite3

import pytest

import retrieval


# ─── cosine_similarity ───────────────────────────────────────────────────

def test_cosine_similarity_identical_vectors():
    v = [1.0, 2.0, 3.0]
    assert retrieval.cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert retrieval.cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_similarity_opposite_vectors():
    a = [1.0, 0.0]
    b = [-1.0, 0.0]
    assert retrieval.cosine_similarity(a, b) == pytest.approx(-1.0)


def test_cosine_similarity_zero_vector_returns_zero():
    a = [0.0, 0.0, 0.0]
    b = [1.0, 2.0, 3.0]
    assert retrieval.cosine_similarity(a, b) == 0.0


# ─── get_top_chunks / get_db_stats ───────────────────────────────────────

@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Geçici bir SQLite DB oluşturur ve retrieval.DB_PATH'i buna yönlendirir."""
    db_path = tmp_path / "rag.db"
    monkeypatch.setattr(retrieval, "DB_PATH", str(db_path))

    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            source TEXT DEFAULT 'Genel',
            embedding TEXT NOT NULL
        )
    """)

    rows = [
        ("Q close",  "A close",  "s1", [1.0, 0.0, 0.0]),
        ("Q medium", "A medium", "s2", [0.7, 0.7, 0.0]),
        ("Q far",    "A far",    "s3", [-1.0, 0.0, 0.0]),
    ]
    for question, answer, source, emb in rows:
        conn.execute(
            "INSERT INTO documents (question, answer, source, embedding) VALUES (?, ?, ?, ?)",
            (question, answer, source, json.dumps(emb)),
        )
    conn.commit()
    conn.close()
    return db_path


def test_get_top_chunks_orders_by_similarity(temp_db):
    query_embedding = [1.0, 0.0, 0.0]
    results = retrieval.get_top_chunks(query_embedding, top_k=2)

    assert len(results) == 2
    assert results[0]["question"] == "Q close"
    assert results[1]["question"] == "Q medium"
    assert results[0]["score"] > results[1]["score"]


def test_get_top_chunks_respects_top_k(temp_db):
    results = retrieval.get_top_chunks([1.0, 0.0, 0.0], top_k=1)
    assert len(results) == 1


def test_get_top_chunks_missing_db_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "DB_PATH", str(tmp_path / "does_not_exist.db"))
    with pytest.raises(FileNotFoundError):
        retrieval.get_top_chunks([1.0, 0.0, 0.0])


def test_get_top_chunks_empty_table_returns_empty_list(tmp_path, monkeypatch):
    db_path = tmp_path / "empty.db"
    monkeypatch.setattr(retrieval, "DB_PATH", str(db_path))
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            source TEXT DEFAULT 'Genel',
            embedding TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

    assert retrieval.get_top_chunks([1.0, 0.0, 0.0]) == []


def test_get_db_stats_no_db(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "DB_PATH", str(tmp_path / "missing.db"))
    stats = retrieval.get_db_stats()
    assert stats == {"count": 0, "exists": False}


def test_get_db_stats_with_data(temp_db):
    stats = retrieval.get_db_stats()
    assert stats["exists"] is True
    assert stats["count"] == 3
