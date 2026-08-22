# First Aid AI — Local RAG Assistant

Microsoft Foundry Local üzerinde tamamen **çevrimdışı** çalışan, RAG
(Retrieval-Augmented Generation) tabanlı bir ilk yardım Q&A asistanı.
Kullanıcının sorusu yerel bir SQLite veritabanındaki ilk yardım
sorular/cevaplarıyla eşleştirilir, en alakalı bilgi bulunup yerel bir
LLM ile kullanıcıya sunulur — hiçbir istek internete çıkmaz.

> Referans: [Building Your First Local RAG Application with Foundry Local](https://techcommunity.microsoft.com/blog/azuredevcommunityblog/building-your-first-local-rag-application-with-foundry-local/4501968)

## Mimari

```
Kullanıcı (Web UI)
      │  soru
      ▼
Flask (app.py) ── /ask ─────────────────┐
      │                                 │
      ▼                                 │
1. Soruyu embed et (Foundry Local)      │
2. SQLite'daki tüm embedding'lerle      │
   cosine similarity hesapla,           │
   en alakalı chunk'ı bul (retrieval.py)│
3. Skor eşiğin altındaysa               │
   "bilmiyorum" döndür                  │
4. Değilse, bulunan bağlamı LLM'e       │
   verip kullanıcıya uygun formatta     │
   cevap üret (llm.py)                  │
      │                                 │
      ▼                                 │
JSON cevap + kaynak bilgisi ────────────┘
```

| Katman | Dosya | Sorumluluk |
|---|---|---|
| Veri işleme | `ingest.py` | CSV/JSON okur, embed eder, `db/rag.db`'ye yazar |
| Retrieval | `retrieval.py` | Cosine similarity ile en alakalı kayıtları bulur |
| LLM entegrasyonu | `llm.py` | Foundry Local chat/embedding istemcilerini yönetir, prompt kurar |
| Web sunucu | `app.py` | Flask API (`/`, `/ask`, `/health`) |
| Arayüz | `templates/index.html`, `static/style.css` | Sohbet arayüzü |
| Bağlantı testi | `main.py` | Foundry Local kurulumunu tek seferlik doğrulamak için basit script |

## Kullanılan modeller (Foundry Local kataloğu)

- **Chat modeli:** `qwen2.5-7b` (`llm.py` → `CHAT_MODEL`) — daha güçlü akıl
  yürütme için tercih edildi. Daha hızlı yanıt gerekiyorsa `qwen2.5-0.5b`
  ile değiştirilebilir (tek satır değişiklik).
- **Embedding modeli:** `qwen3-embedding-0.6b` (`llm.py`/`ingest.py` →
  `EMBEDDING_MODEL`).

## Kurulum

```bash
# 1. Sanal ortam oluştur
python -m venv venv
source venv/bin/activate        

# 2. Bağımlılıkları kur
pip install -r requirements.txt

# 3. Foundry Local'in kurulu ve çalışır durumda olduğundan emin ol
foundry server start
```

## Kullanım

```bash
# 1. Veriyi işle (ilk kurulumda bir kere)
python ingest.py --file data/merged_data.csv

# 2. Uygulamayı başlat
python app.py
# veya hepsini otomatik yapan script:
./start.sh
```

Tarayıcıda `http://localhost:5001` adresini açıp soru sorabilirsiniz.

### Bağlantıyı hızlıca doğrulamak için

```bash
python main.py
```

## Testler

```bash
pip install pytest   # requirements.txt içinde zaten var
pytest tests/ -v
```

- `tests/test_retrieval.py`, `tests/test_ingest.py`, `tests/test_app.py`:
  Foundry Local gerektirmeyen saf mantığı (cosine similarity, kolon
  algılama, DB şeması, Flask endpoint davranışı) otomatik test eder.
  `tests/conftest.py`, `foundry_local_sdk` paketini gerçek donanım
  olmadan import edilebilmesi için sahte (stub) bir modülle değiştirir.
- `tests/manual_qa_test_plan.md`: Gerçek modellerle uçtan uca elle
  çalıştırılacak senaryoları listeler (cevaplanabilir/cevaplanamaz
  sorular, sınır durumları, performans gözlemi).

## Tasarım kararları ve kısıtlar

- **Brute-force retrieval:** `retrieval.py`, her sorguda tüm belgelerin
  embedding'lerini belleğe okuyup cosine similarity hesaplar. Veri seti
  küçük (~350 satır) olduğu için bu yeterlidir; büyük veri setlerinde
  özel bir vektör veritabanı (örn. FAISS, sqlite-vec) gerekir.
  `merged_data.csv` içindeki her satır zaten yapılandırılmış bir
  soru-cevap çifti olduğundan ayrıca paragraf/chunk bölme adımına
  gerek duyulmamıştır.
- **Güvenlik eşiği:** `llm.py` içindeki `SIMILARITY_THRESHOLD = 0.40`
  değerinin altındaki eşleşmeler için model hiç çağrılmaz, doğrudan
  "güvenilir bilgi bulunamadı" mesajı döndürülür — halüsinasyonu önlemek
  için tasarlandı.
- **Sistem promptu:** Model, bulunan bağlamın dışına çıkmaması için
  katı bir "sadece bağlamı biçimlendir" talimatıyla sınırlandırılmıştır
  (`llm.py` → `SYSTEM_PROMPT`).
- **Sorgu önbelleği:** Aynı soru tekrar sorulduğunda tutarlı cevap
  vermek için basit bir bellek-içi önbellek kullanılır
  (`RAGEngine._query_cache`); uygulama yeniden başlatıldığında sıfırlanır.
- Bu bir eğitim/demo projesidir; tıbbi tavsiye yerine geçmez.

## Proje yapısı

```
.
├── app.py                    # Flask web sunucusu
├── ingest.py                 # Veri işleme / embedding pipeline
├── retrieval.py               # Cosine similarity ile arama
├── llm.py                     # Foundry Local chat & embedding istemcileri
├── main.py                    # Tek seferlik bağlantı testi
├── data/merged_data.csv       # İlk yardım Q&A veri seti
├── db/rag.db                  # SQLite veritabanı (ingest.py tarafından oluşturulur)
├── templates/index.html       # Sohbet arayüzü
├── static/style.css           # Arayüz stilleri
├── start.sh                   # Tüm sistemi tek komutla başlatan script
├── requirements.txt
└── tests/
    ├── conftest.py             # foundry_local_sdk stub
    ├── test_retrieval.py
    ├── test_ingest.py
    ├── test_app.py
    └── manual_qa_test_plan.md
```
