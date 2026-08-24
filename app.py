"""
app.py — Web sunucusu.
Üç endpoint sunar: ana sayfa, soru-cevap ve sistem durumu.
"""

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from llm import rag_engine
from retrieval import get_top_chunks, get_db_stats

app = Flask(__name__)
CORS(app)


@app.route("/")
def index():
    """Ana sayfayı döndürür."""
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    """Soruyu alır, RAG pipeline'ını çalıştırır, cevabı döndürür."""
    data = request.get_json(silent=True)
    if not data or not data.get("question", "").strip():
        return jsonify({"success": False, "error": "Soru boş olamaz."}), 400

    user_question = data["question"].strip()

    try:
        # Soruyu vektöre dönüştür
        query_embedding = rag_engine.embed(user_question)

        # En yakın 3 kaynağı bul
        top_chunks = get_top_chunks(query_embedding, top_k=3)

        # Cevabı üret
        answer = rag_engine.answer(user_question, top_chunks)

        # Kaynak bilgilerini hazırla
        def clean_question(raw: str) -> str:
            """Ham soru metnindeki köşeli parantez ve tırnakları temizler."""
            import ast, re
            try:
                parsed = ast.literal_eval(raw)
                if isinstance(parsed, list) and parsed:
                    return str(parsed[0])
            except Exception:
                pass
            # Manuel temizleme
            cleaned = re.sub(r'^\[[\"\']|[\"\'].*$', '', raw).strip()
            return cleaned or raw

        sources = [
            {
                "question": clean_question(chunk["question"]),
                "score": round(chunk["score"] * 100, 1)
            }
            for chunk in top_chunks
            if chunk["score"] >= 0.35
        ]

        return jsonify({
            "success": True,
            "answer": answer,
            "sources": sources
        })

    except FileNotFoundError as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 503

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Bir hata oluştu: {str(e)}"
        }), 500


@app.route("/health")
def health():
    """Sistem ve veritabanı durumunu döndürür."""
    stats = get_db_stats()
    return jsonify({
        "status": "ok",
        "models_loaded": rag_engine._initialized,
        "database": stats
    })


if __name__ == "__main__":
    # Modelleri başlangıçta yükle
    print("=" * 50)
    print("  🚑 Acil Yardım RAG Asistanı")
    print("=" * 50)
    rag_engine.initialize()

    db_stats = get_db_stats()
    if not db_stats["exists"]:
        print("⚠️  UYARI: Veritabanı bulunamadı!")
        print("   Önce şunu çalıştırın: python ingest.py --file data/merged_data.csv")
    else:
        print(f"📚 Veritabanı hazır: {db_stats['count']} belge")

    print("\n🌐 Sunucu başlatılıyor: http://localhost:5001")
    print("   Durdurmak için: Ctrl+C\n")
    app.run(host="0.0.0.0", port=5001, debug=False)
