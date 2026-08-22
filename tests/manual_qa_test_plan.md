# Manuel Test Planı — First Aid RAG Assistant

Bu doküman, proje planındaki Faz 3 / Hafta 5 ("System Testing & Evaluation")
gereksinimine karşılık gelir. `pytest` testleri (bkz. `tests/test_*.py`) saf
kod mantığını otomatik doğrular; bu liste ise **uçtan uca, gerçek Foundry
Local modelleriyle** çalıştırılıp elle değerlendirilecek senaryoları içerir.

Uygulamayı başlatmak için: `./start.sh` veya `python app.py`, ardından
`http://localhost:5001` adresinden soruları test edin.

Her satır için: soruyu sor → cevabı ve kaynak skorunu kaydet → "Beklenen"
ile karşılaştır → Geçti/Kaldı işaretle.

## 1. Cevaplanabilir sorular (veri setinde karşılığı var)

| # | Soru | Beklenen davranış |
|---|------|--------------------|
| 1 | What to do if someone has a cardiac arrest? | CPR/911 arama adımlarını içeren, `merged_data.csv`'deki cevaba dayanan bir yanıt; kaynak skoru yüksek (>%70) |
| 2 | what to do if someone is choking? | Heimlich manevrası / sırt vuruşu gibi adımlar; ilgili kaynak gösterilmeli |
| 3 | what to do in case of burns? | Yanık derecelerine göre ilk müdahale adımları |
| 4 | What are the different degrees of burns? | 1., 2., 3. derece yanık tanımları |
| 5 | What to do if a baby is choking? | Bebeklere özel boğulma müdahalesi (yetişkinden farklı olmalı) |

## 2. Cevaplanamaz / veri setinde olmayan sorular

| # | Soru | Beklenen davranış |
|---|------|--------------------|
| 6 | How do I fix my car's brakes? | "Güvenilir bilgi bulunamadı" mesajı (`llm.py` → `SIMILARITY_THRESHOLD = 0.40` altı) |
| 7 | What's the capital of France? | Aynı şekilde bilgi bulunamadı mesajı, uydurma cevap YOK |
| 8 | asdkjaslkdj random gibberish | Anlamsız girdi için de güvenli "bilmiyorum" cevabı |

## 3. Sınır (edge case) durumları

| # | Senaryo | Beklenen davranış |
|---|---------|--------------------|
| 9 | Boş soru gönder (`{"question": ""}`) | HTTP 400, `success: false`, "Soru boş olamaz." |
| 10 | Sadece boşluk içeren soru (`"   "`) | HTTP 400 (backend `.strip()` ile yakalamalı) |
| 11 | Çok uzun / çok satırlı soru | Uygulama çökmemeli, makul bir cevap veya "bilmiyorum" dönmeli |
| 12 | Veritabanı yokken (`db/rag.db` silinmiş) soru sorma | HTTP 503, "Veritabanı bulunamadı" hatası (`ingest.py` çalıştırılmalı uyarısı) |
| 13 | Aynı soruyu iki kez sorma | `llm.py`'deki `_query_cache` sayesinde ikinci cevap birebir aynı olmalı |
| 14 | `/health` endpoint'i çağırma | `status: ok`, `database.count` doğru satır sayısını göstermeli |

## 4. Performans gözlemi

- Her soru için yanıt süresini not edin (hedef: küçük/orta modelde ~1-5 saniye).
- `CHAT_MODEL = "qwen2.5-7b"` ile 0.5B modele göre yanıt süresi belirgin
  şekilde artabilir — kabul edilebilir mi, yoksa `llm.py`'de daha küçük bir
  modele mi dönülmeli, bu satırda karar verin.

## Sonuç şablonu

```
Tarih:
Test edilen model: (CHAT_MODEL değeri)
Toplam senaryo: 14
Geçti: __ / Kaldı: __
Bulunan sorunlar:
  -
Planlanan düzeltmeler:
  -
```
