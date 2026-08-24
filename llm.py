"""
llm.py — Model yönetimi.
Foundry Local üzerine chat ve embedding modellerini başlatır ve kullanır.
"""

import os
import sys
from typing import Any

from foundry_local_sdk import Configuration, FoundryLocalManager  # type: ignore

# Kullanılacak modeller
CHAT_MODEL      = "qwen2.5-1.5b"            # Orta seviye (hız ve zeka dengesi)
EMBEDDING_MODEL = "qwen3-embedding-0.6b"  # Embedding üretimi için

# Benzerlik eşiği: altındaki sonuçlar için model çağrılmaz
# 0.40 = biraz gevşek, 0.55 = sıkı (sadece yüksek eşleşme)
SIMILARITY_THRESHOLD = 0.40

# Sistem promptu — modelin davranışını sınırlandırır
SYSTEM_PROMPT = """You are a helpful first-aid assistant.
Answer the user's question using ONLY the provided context below.
Rules:
1. Use the context to give a clear, concise, and accurate answer.
2. If the context contains information from multiple sources, combine them into a coherent answer.
3. If the context does not contain enough information to answer, say: "I don't have enough information to answer that. Please consult a healthcare professional."
4. Do NOT use any knowledge outside of the provided context.
5. Keep your answer concise and practical.
"""


class RAGEngine:
    """Chat ve embedding modellerini bir arada yöneten sınıf."""

    def __init__(self) -> None:
        self._manager: Any          = None
        self._chat_client: Any      = None
        self._embedding_client: Any = None
        self._initialized: bool     = False

    def initialize(self) -> None:
        """Foundry Local'i başlatır ve modelleri yükler."""
        if self._initialized:
            return

        print("🚀 Foundry Local başlatılıyor...")
        config = Configuration(app_name="RAG_Assistant")
        FoundryLocalManager.initialize(config)
        self._manager = FoundryLocalManager.instance

        # Embedding modeli
        print(f"📥 Embedding modeli yükleniyor: {EMBEDDING_MODEL}")
        emb_model = self._manager.catalog.get_model(EMBEDDING_MODEL)
        if emb_model is None:
            print(f"❌ Embedding modeli bulunamadı: {EMBEDDING_MODEL}")
            sys.exit(1)
        emb_model.download()
        emb_model.load()
        self._embedding_client = emb_model.get_embedding_client()

        # Chat modeli
        print(f"💬 Chat modeli yükleniyor: {CHAT_MODEL}")
        chat_model = self._manager.catalog.get_model(CHAT_MODEL)
        if chat_model is None:
            print(f"❌ Chat modeli bulunamadı: {CHAT_MODEL}")
            sys.exit(1)
        chat_model.download()
        chat_model.load()
        self._chat_client = chat_model.get_chat_client()

        self._initialized = True
        print("✅ Tüm modeller hazır!\n")

    def embed(self, text: str) -> list[float]:
        """Metni embedding vektörüne dönüştürür."""
        result = self._embedding_client.generate_embedding(text)  # type: ignore[union-attr]
        if hasattr(result, "data"):
            return result.data[0].embedding
        elif isinstance(result, list):
            return result
        return list(result)

    def answer(self, user_question: str, context_chunks: list[dict]) -> str:
        """Generates an answer from the LLM using retrieval results."""
        # Filter out results below threshold
        relevant_chunks = [
            c for c in context_chunks if c["score"] >= SIMILARITY_THRESHOLD
        ]

        if not relevant_chunks:
            return (
                "⚠️ I couldn't find reliable information on this topic. "
                "Please contact a healthcare professional or call emergency services."
            )

        # Sonuçları numaralı bağlam olarak birleştir
        context_parts = []
        for i, chunk in enumerate(relevant_chunks, 1):
            context_parts.append(
                f"[Source {i}] Q: {chunk['question']}\n"
                f"A: {chunk['answer']}"
            )
        combined_context = "\n\n".join(context_parts)

        # Modele gönderilecek mesajlar
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Context:\n{combined_context}\n\n"
                    f"Question: {user_question}"
                )
            }
        ]

        # Aynı soruya tutarlı cevap verebilmek için basit önbelleğ
        if not hasattr(self, "_query_cache"):
            self._query_cache: dict[str, str] = {}

        cache_key = user_question.strip().lower()
        if cache_key in self._query_cache:
            return self._query_cache[cache_key]

        response = self._chat_client.complete_chat(messages)  # type: ignore[union-attr]
        answer_text = response.choices[0].message.content.strip()

        # Markdown biçimlendirmesini temizle
        import re
        answer_text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', answer_text)  # bold/italic
        answer_text = re.sub(r'#{1,6}\s*', '', answer_text)  # başlıklar

        # Önbelleğe kayıt
        self._query_cache[cache_key] = answer_text

        return answer_text


# Singleton instance
rag_engine = RAGEngine()
