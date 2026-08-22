"""
ingest.py — Veri İşleme & Embedding Pipeline
---------------------------------------------
Kaggle'dan indirilen acil yardım Q&A CSV/JSON dosyasını okur,
her satırı Foundry Local ile embed eder ve SQLite'a kaydeder.

Kullanım:
    python ingest.py --file data/emergency_qa.csv
    python ingest.py --file data/emergency_qa.json
"""

import argparse
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

from foundry_local_sdk import Configuration, FoundryLocalManager  # type: ignore[import]

# ─── Sabitler ────────────────────────────────────────────────────────────────
DB_PATH = os.path.join("db", "rag.db")
EMBEDDING_MODEL = "qwen3-embedding-0.6b"  # Küçük ve hızlı embedding modeli

# Olası kolon isimleri (Kaggle dataset'e göre otomatik algılanır)
QUESTION_COLS = ["question", "Question", "soru", "query", "Q"]
ANSWER_COLS   = ["answer", "Answer", "cevap", "response", "A", "text"]
SOURCE_COLS   = ["category", "Category", "source", "topic", "type", "tag"]


def chunk_text(text: str, max_chars: int = 500, overlap: int = 50) -> list[str]:
    """
    Uzun bir metni daha küçük parçalara (chunk) böler.
    
    Paragraf sınırlarına göre böler; eğer tek paragraf max_chars'dan
    uzunsa, cümle sınırlarında böler.
    
    Bu fonksiyon, plan gereği eğitimsel amaçla eklenmiştir.
    Mevcut CSV veri seti zaten yapılandırılmış Q&A çiftleri olduğundan
    bu fonksiyon yalnızca uzun metin dosyaları (txt, md vb.)
    işlenirken kullanılır.
    
    Args:
        text: Bölünecek metin
        max_chars: Her chunk'ın maksimum karakter uzunluğu
        overlap: Chunk'lar arası örtüşme (bağlam kaybını önlemek için)
    
    Returns:
        Metin parçalarının listesi
    """
    if len(text) <= max_chars:
        return [text]

    # Önce paragraflara böl
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    current_chunk = ""

    for para in paragraphs:
        # Paragraf tek başına sığıyorsa mevcut chunk'a ekle
        if len(current_chunk) + len(para) + 2 <= max_chars:
            current_chunk = f"{current_chunk}\n\n{para}".strip()
        else:
            # Mevcut chunk'ı kaydet
            if current_chunk:
                chunks.append(current_chunk)
            # Paragraf çok uzunsa cümlelere böl
            if len(para) > max_chars:
                sentences = para.replace(". ", ".\n").split("\n")
                current_chunk = ""
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) + 1 <= max_chars:
                        current_chunk = f"{current_chunk} {sentence}".strip()
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                        current_chunk = sentence
            else:
                current_chunk = para

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# ─── Yardımcı Fonksiyonlar ───────────────────────────────────────────────────

def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """DataFrame içinde aday kolon isimlerinden birini bulur."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def load_dataset(filepath: str) -> pd.DataFrame:
    """CSV veya JSON dosyasını okur ve standart forma getirir."""
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".csv":
        df = pd.read_csv(filepath)
    elif ext in (".json", ".jsonl"):
        df = pd.read_json(filepath, lines=(ext == ".jsonl"))
    else:
        raise ValueError(f"Desteklenmeyen dosya formatı: {ext}. CSV veya JSON kullanın.")

    # Kolon isimlerini tespit et
    q_col = find_column(df, QUESTION_COLS)
    a_col = find_column(df, ANSWER_COLS)
    s_col = find_column(df, SOURCE_COLS)

    if not q_col or not a_col:
        print("⚠️  Kolon isimleri otomatik algılanamadı.")
        print(f"   Mevcut kolonlar: {list(df.columns)}")
        q_col = input("   Soru kolonu adını girin: ").strip()
        a_col = input("   Cevap kolonu adını girin: ").strip()
        s_col = input("   Kaynak/kategori kolonu (opsiyonel, boş bırakabilirsin): ").strip() or None

    # Standart isimlere yeniden adlandır
    rename_map = {q_col: "question", a_col: "answer"}
    if s_col:
        rename_map[s_col] = "source"
    df = df.rename(columns=rename_map)

    if "source" not in df.columns:
        df["source"] = "Genel"

    # Boş satırları temizle
    df = df.dropna(subset=["question", "answer"]).reset_index(drop=True)
    print(f"✅  Dataset yüklendi: {len(df)} satır | Kolonlar: question, answer, source")
    return df[["question", "answer", "source"]]


def setup_database(db_path: str):
    """SQLite veritabanı ve tabloyu oluşturur."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            question    TEXT    NOT NULL,
            answer      TEXT    NOT NULL,
            source      TEXT    DEFAULT 'Genel',
            embedding   TEXT    NOT NULL  -- JSON serialize edilmiş float listesi
        )
    """)
    conn.commit()
    return conn


def embed_text(embedding_client, text: str) -> list[float]:
    """Bir metni embedding vektörüne dönüştürür."""
    result = embedding_client.generate_embedding(text)
    # SDK farklı dönüş formatları kullanabilir
    if hasattr(result, "data"):
        return result.data[0].embedding
    elif isinstance(result, list):
        return result
    else:
        return list(result)


def ingest(filepath: str, limit: int | None = None):
    """
    Ana ingestion fonksiyonu:
    1. Veriyi yükle
    2. Foundry Local embedding modelini başlat
    3. Her satırı embed et ve SQLite'a kaydet
    """
    # 1. Veriyi yükle
    df = load_dataset(filepath)
    if limit:
        df = df.head(limit)
        print(f"⚠️  Test modu: yalnızca ilk {limit} satır işlenecek")

    # 2. Foundry Local başlat
    print(f"\n🚀 Foundry Local başlatılıyor (embedding modeli: {EMBEDDING_MODEL})...")
    config = Configuration(app_name="RAG_Ingest")
    FoundryLocalManager.initialize(config)
    manager = FoundryLocalManager.instance

    embed_model = manager.catalog.get_model(EMBEDDING_MODEL)
    if embed_model is None:
        print(f"❌ HATA: '{EMBEDDING_MODEL}' modeli kataloğunda bulunamadı!")
        sys.exit(1)

    print(f"📥 Embedding modeli indiriliyor/yükleniyor: {EMBEDDING_MODEL}")
    embed_model.download()
    embed_model.load()
    embedding_client = embed_model.get_embedding_client()

    # 3. SQLite veritabanı kur
    conn = setup_database(DB_PATH)

    # Mevcut kayıt sayısını kontrol et
    existing = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    if existing > 0:
        ans = input(f"\n⚠️  Veritabanında {existing} kayıt var. Sıfırlayıp yeniden eklemek ister misin? (e/h): ")
        if ans.lower() == "e":
            conn.execute("DELETE FROM documents")
            conn.commit()
            print("🗑️  Eski kayıtlar silindi.")
        else:
            print("ℹ️  Mevcut kayıtlar korunuyor, yalnızca yeni satırlar ekleniyor.")

    # 4. Her satırı embed et ve kaydet
    print(f"\n📝 {len(df)} satır işleniyor...")
    batch_size = 10

    for idx, (_, row) in enumerate(df.iterrows()):
        # Embedding için soru+cevap birleştir (daha zengin semantik)
        combined_text = f"Soru: {row['question']}\nCevap: {row['answer']}"
        embedding = embed_text(embedding_client, combined_text)
        embedding_json = json.dumps(embedding)

        conn.execute(
            "INSERT INTO documents (question, answer, source, embedding) VALUES (?, ?, ?, ?)",
            (row["question"], row["answer"], row["source"], embedding_json)
        )

        # Her 10 kayıtta bir commit et ve ilerlemeyi göster
        if (idx + 1) % batch_size == 0:
            conn.commit()
            print(f"   ✔ {idx + 1}/{len(df)} satır işlendi", end="\r")

    conn.commit()
    conn.close()

    print(f"\n\n✅ Ingestion tamamlandı!")
    print(f"   📂 Veritabanı: {os.path.abspath(DB_PATH)}")
    print(f"   📊 İşlenen satır: {len(df)}")
    print(f"\nSıradaki adım: python app.py  →  Chatbot'u başlat")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Veri İşleme Pipeline")
    parser.add_argument("--file",  required=True, help="Dataset dosya yolu (CSV veya JSON)")
    parser.add_argument("--limit", type=int,      help="Test için işlenecek maksimum satır sayısı")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"❌ Dosya bulunamadı: {args.file}")
        sys.exit(1)

    ingest(args.file, limit=args.limit)
