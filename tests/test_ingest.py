"""
test_ingest.py — ingest.py için birim testleri
--------------------------------------------------
Foundry Local'e ihtiyaç duymayan saf mantığı test eder:
kolon algılama, dataset yükleme/normalize etme ve DB şeması kurulumu.
"""

import sqlite3

import pandas as pd
import pytest

import ingest


# ─── find_column ─────────────────────────────────────────────────────────

def test_find_column_matches_known_candidate():
    df = pd.DataFrame(columns=["Question", "Answer"])
    assert ingest.find_column(df, ingest.QUESTION_COLS) == "Question"


def test_find_column_returns_none_when_missing():
    df = pd.DataFrame(columns=["foo", "bar"])
    assert ingest.find_column(df, ingest.QUESTION_COLS) is None


# ─── load_dataset ─────────────────────────────────────────────────────────

def test_load_dataset_standard_columns(tmp_path):
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({
        "question": ["Q1", "Q2", None],
        "answer": ["A1", "A2", "A3"],
    }).to_csv(csv_path, index=False)

    df = ingest.load_dataset(str(csv_path))

    assert list(df.columns) == ["question", "answer", "source"]
    # Boş 'question' satırı temizlenmiş olmalı
    assert len(df) == 2
    assert (df["source"] == "Genel").all()


def test_load_dataset_alternate_column_names(tmp_path):
    csv_path = tmp_path / "data_tr.csv"
    pd.DataFrame({
        "soru": ["Q1", "Q2"],
        "cevap": ["A1", "A2"],
        "category": ["ilkyardim", "ilkyardim"],
    }).to_csv(csv_path, index=False)

    df = ingest.load_dataset(str(csv_path))

    assert list(df.columns) == ["question", "answer", "source"]
    assert df["source"].tolist() == ["ilkyardim", "ilkyardim"]


def test_load_dataset_json(tmp_path):
    json_path = tmp_path / "data.json"
    pd.DataFrame({
        "question": ["Q1"],
        "answer": ["A1"],
    }).to_json(json_path, orient="records")

    df = ingest.load_dataset(str(json_path))
    assert len(df) == 1
    assert df.iloc[0]["question"] == "Q1"


def test_load_dataset_unsupported_extension(tmp_path):
    bad_path = tmp_path / "data.txt"
    bad_path.write_text("irrelevant")

    with pytest.raises(ValueError):
        ingest.load_dataset(str(bad_path))


# ─── setup_database ─────────────────────────────────────────────────────

def test_setup_database_creates_table_and_allows_insert(tmp_path):
    db_path = tmp_path / "nested" / "rag.db"
    conn = ingest.setup_database(str(db_path))

    assert db_path.exists()

    conn.execute(
        "INSERT INTO documents (question, answer, source, embedding) VALUES (?, ?, ?, ?)",
        ("Q", "A", "Genel", "[0.1, 0.2]"),
    )
    conn.commit()

    count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    assert count == 1
    conn.close()


def test_setup_database_is_idempotent(tmp_path):
    db_path = tmp_path / "rag.db"
    conn1 = ingest.setup_database(str(db_path))
    conn1.execute(
        "INSERT INTO documents (question, answer, source, embedding) VALUES (?, ?, ?, ?)",
        ("Q", "A", "Genel", "[0.1]"),
    )
    conn1.commit()
    conn1.close()

    # Aynı DB'ye ikinci kez bağlanmak mevcut veriyi silmemeli (CREATE TABLE IF NOT EXISTS)
    conn2 = ingest.setup_database(str(db_path))
    count = conn2.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    assert count == 1
    conn2.close()


# ─── embed_text ─────────────────────────────────────────────────────────

class _FakeEmbeddingDataItem:
    def __init__(self, embedding):
        self.embedding = embedding


class _FakeEmbeddingResultWithData:
    def __init__(self, embedding):
        self.data = [_FakeEmbeddingDataItem(embedding)]


class _FakeEmbeddingClient:
    def __init__(self, style: str):
        self.style = style

    def generate_embedding(self, text):
        vec = [0.1, 0.2, 0.3]
        if self.style == "data":
            return _FakeEmbeddingResultWithData(vec)
        if self.style == "list":
            return vec
        return iter(vec)


def test_embed_text_handles_data_attribute_response():
    client = _FakeEmbeddingClient("data")
    assert ingest.embed_text(client, "hello") == [0.1, 0.2, 0.3]


def test_embed_text_handles_plain_list_response():
    client = _FakeEmbeddingClient("list")
    assert ingest.embed_text(client, "hello") == [0.1, 0.2, 0.3]


def test_embed_text_handles_iterable_response():
    client = _FakeEmbeddingClient("other")
    assert ingest.embed_text(client, "hello") == [0.1, 0.2, 0.3]
