"""
app.py — Flask Web Sunucusu
----------------------------
RAG chatbot'un web arayüzünü sunar.
Endpoint'ler:
  GET  /          → Ana sayfa (index.html)
  POST /ask       → Soru sor, cevap al
  GET  /health    → Sistem durumu
"""

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from llm import rag_engine
from retrieval import get_top_chunks, get_db_stats

app = Flask(__name__)
CORS(app)


@app.route("/")
def index():
    """Ana sayfa — chat arayüzü."""
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    """
    Kullanıcının sorusunu alır, RAG pipeline'ını çalıştırır ve cevap döndürür.
    
    Request body (JSON):
        {"question": "What to do for a bleeding wound?"}
    
    Response (JSON):
        {
          "answer": "...",
          "sources": [{"question": "...", "score": 0.89}, ...],
          "success": true
        }
    """
    data = request.get_json(silent=True)
    if not data or not data.get("question", "").strip():
        return jsonify({"success": False, "error": "Soru boş olamaz."}), 400

    user_question = data["question"].strip()

    try:
        # 1. Soruyu embed et
        query_embedding = rag_engine.embed(user_question)

        # 2. En alakalı chunk'ları getir (plan gereği 2-3 chunk)
        top_chunks = get_top_chunks(query_embedding, top_k=3)

        # 3. LLM ile cevap üret
        answer = rag_engine.answer(user_question, top_chunks)

        # 4. Kaynak bilgilerini hazırla (UI'da gösterilecek)
        def clean_question(raw: str) -> str:
            """["How to treat X?", "What to do for X?"] → 'How to treat X?'"""
            import ast, re
            try:
                parsed = ast.literal_eval(raw)
                if isinstance(parsed, list) and parsed:
                    return str(parsed[0])
            except Exception:
                pass
            # Köşeli parantez ve tırnak varsa elle temizle
            cleaned = re.sub(r'^\[[\"\']|[\"\'].*$', '', raw).strip()
            return cleaned or raw

        sources = [
            {
                "question": clean_question(chunk["question"]),
                "score": round(chunk["score"] * 100, 1)  # % olarak
            }
            for chunk in top_chunks
            if chunk["score"] >= 0.35  # çok düşük skorları gösterme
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
    """Sistem durumunu ve veritabanı istatistiklerini döndürür."""
    stats = get_db_stats()
    return jsonify({
        "status": "ok",
        "models_loaded": rag_engine._initialized,
        "database": stats
    })


if __name__ == "__main__":
    # Uygulama başlarken modelleri yükle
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
