# First Aid AI — Proje Sunum Dosyası

---

## Proje Nedir?

Microsoft Foundry Local kullanarak tamamen çevrimdışı çalışan bir ilk yardım asistanı geliştirdim. Kullanıcı soru sorar, sistem veri tabanında en alakalı bilgiyi bulur ve yerel bir dil modeliyle yanıt üretir. Hiçbir veri internete gitmez.

Amacım RAG mimarisini sıfırdan öğrenmek ve gerçek bir veri seti üzerinde çalışan bir uygulama yapmaktı.

---

## Kullandığım Teknolojiler

| Teknoloji | Ne İçin Kullandım |
|---|---|
| Python | Ana programlama dili |
| Microsoft Foundry Local SDK | Yapay zeka modellerini bilgisayarımda çalıştırmak |
| Qwen2.5-1.5b | Kullanıcıya cevap üreten chat modeli |
| Qwen3-Embedding-0.6b | Metinleri vektöre dönüştüren model |
| Flask | Web sunucusu ve API |
| SQLite | Vektörleri saklamak için hafif veritabanı |
| NumPy | Benzerlik hesabı |
| HTML / CSS / JavaScript | Kullanıcı arayüzü |
| pytest | Otomatik testler |

---

## Ne Yaptım?

Projeyi dört adımlı bir pipeline olarak kurdum:

```
Kullanıcı soruyor
     │
     ▼
1. EMBED    → Soruyu sayısal vektöre dönüştür
2. RETRIEVE → Veritabanındaki 690 kayıtla karşılaştır, en yakın 3'ü bul
3. GENERATE → Bulunan bilgiyi LLM'e bağlam olarak ver, cevap üret
4. RESPOND  → Cevabı kullanıcıya göster
```

**Geliştirdiğim dosyalar:**

| Dosya | Görevi |
|---|---|
| `ingest.py` | CSV'yi okur, embed eder, SQLite'a yazar |
| `retrieval.py` | Cosine similarity ile arama yapar, tekrar eden kaynakları temizler |
| `llm.py` | Modelleri yönetir, sistem promptunu ve önbelleği içerir |
| `app.py` | Flask API (/, /ask, /health) |
| `start.sh` | Her şeyi tek komutla başlatır |
| `templates/index.html` | Chat arayüzü |
| `static/style.css` | Açık kırmızı tonlu modern tasarım |
| `tests/test_app.py` | 7 otomatik birim testi |

---

## Veri Seti

`data/merged_data.csv` dosyasında İngilizce ilk yardım soru-cevap çiftleri bulunuyor. CPR, boğulma, yanıklar, kırıklar, burun kanaması, zehirlenme gibi konuları kapsıyor. Toplamda 690 kayıt veritabanına işlendi.

---

## Aldığım Önemli Kararlar

**Benzerlik eşiği:** Skoru 0.40'ın altında kalan sorgular için model hiç çağrılmıyor, sistem doğrudan "bilmiyorum" diyor. Bu sayede modelin veritabanı dışı bilgiler üretmesi (halüsinasyon) önleniyor.

**Sistem promptu:** Modele "yalnızca verilen bağlamı kullan, dışına çıkma" talimatı verdim.

**Kaynak tekilleştirme:** Aynı soru birden fazla kez veritabanında olabiliyordu. En yüksek skoru tutup geri kalanları eledim.

**Model seçimi:** 7b çok yavaştı, 0.5b mantık hataları yapıyordu. 1.5b ikisi arasında iyi bir denge noktası oldu.

---

## Neler Öğrendim?

**RAG mimarisi:** LLM'e dışarıdan bilgi vermenin onu yeniden eğitmekten çok daha pratik olduğunu gördüm. Embedding, retrieval ve generation adımlarını sıfırdan kurarak içselleştirdim.

**Vektör benzerliği:** Metinlerin neden sayılara dönüştürüldüğünü ve cosine similarity'nin nasıl çalıştığını NumPy ile elle hesaplayarak anladım.

**Foundry Local:** Büyük dil modellerini bulut yerine kendi bilgisayarımda çalıştırmayı ve yönetmeyi öğrendim.

**Flask API:** Endpoint tasarımı, JSON iletişimi ve hata yönetimini pratikte uyguladım.

**Birim testi:** `pytest` ve mocking ile gerçek model gerektirmeden uygulama mantığını test etmeyi öğrendim.

**Frontend:** Fetch API ile asenkron backend iletişimi, typing animasyonu ve canlı chat arayüzü geliştirdim.

---

## Kazanımlarım

- Yapay zekanın neden "halüsinasyon" yaptığını ve RAG'ın bunu nasıl çözdüğünü anladım.
- Bir projeyi fikirden arayüze kadar uçtan uca geliştirdim.
- LLM'leri kendi bilgisayarımda çalıştırmayı öğrendim.
- Model boyutu, hız ve doğruluk arasındaki dengeyi gerçek testlerle deneyimledim.
- Veri kalitesinin yapay zeka çıktısını doğrudan etkilediğini gördüm.
- Prompt mühendisliğinin model davranışını nasıl şekillendirdiğini kavradım.
- Geliştirme, test, debug ve optimizasyon döngüsünü profesyonel bir akışta yaşadım.

---

## Bundan Sonra Neler Yapılabilir?

- Büyük veri setleri için FAISS veya sqlite-vec ile daha hızlı arama
- Cevapların kelime kelime gerçek zamanlı akması (streaming)
- Türkçe soruları İngilizce veri setiyle eşleştirmek için çeviri katmanı
- Mikrofon ile sesli soru sorma

---

*Referans: [Building Your First Local RAG Application with Foundry Local](https://techcommunity.microsoft.com/blog/azuredevcommunityblog/building-your-first-local-rag-application-with-foundry-local/4501968)*
