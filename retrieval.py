"""
retrieval.py — Semantik Arama (Vector Search)
----------------------------------------------
SQLite'dan embedding'leri çekip cosine similarity ile en alakalı
dokümanları bulan fonksiyonları içerir.
"""

import json
import os
import sqlite3

import numpy as np

DB_PATH = os.path.join("db", "rag.db")


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """İki vektör arasındaki cosine similarity'yi hesaplar (0-1 arası)."""
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def get_top_chunks(query_embedding: list[float], top_k: int = 3) -> list[dict]:
    """
    SQLite'daki tüm belgelerle cosine similarity hesaplayarak
    en alakalı top_k chunk'ı döndürür.

    Returns:
        [{"question": str, "answer": str, "source": str, "score": float}, ...]
    """
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(
            f"Veritabanı bulunamadı: {DB_PATH}\n"
            "Lütfen önce 'python ingest.py --file <dosya>' komutunu çalıştırın."
        )

    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT question, answer, source, embedding FROM documents"
    ).fetchall()
    conn.close()

    if not rows:
        return []

    # Her kayıt için similarity hesapla
    results = []
    for question, answer, source, emb_json in rows:
        doc_embedding = json.loads(emb_json)
        score = cosine_similarity(query_embedding, doc_embedding)
        results.append({
            "question": question,
            "answer": answer,
            "source": source,
            "score": score
        })

    # Aynı soruya sahip kayıtları tekilleştir (en yüksek skoru tut)
    seen: dict[str, dict] = {}
    for item in results:
        key = item["question"].strip().lower()
        if key not in seen or item["score"] > seen[key]["score"]:
            seen[key] = item
    results = list(seen.values())

    # Skora göre sırala ve en iyileri döndür
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def get_db_stats() -> dict:
    """Veritabanı istatistiklerini döndürür."""
    if not os.path.exists(DB_PATH):
        return {"count": 0, "exists": False}
    conn = sqlite3.connect(DB_PATH)
    count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    conn.close()
    return {"count": count, "exists": True}
