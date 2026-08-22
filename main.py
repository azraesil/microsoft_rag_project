# pyrefly: ignore [missing-import]
from foundry_local_sdk import Configuration, FoundryLocalManager  # type: ignore[import]

def main():
    print("Foundry Local M1 üzerinde başlatılıyor...")
    
    # 1. Sistemi başlat
    config = Configuration(app_name="RAG_Projesi")
    FoundryLocalManager.initialize(config)
    manager = FoundryLocalManager.instance
    
    # 2. Qwen modelini çağır ve yükle
    # 'qwen2.5-7b' daha güçlü akıl yürütme sağlar (llm.py ile aynı model).
    # Daha hızlı test için burayı 'qwen2.5-0.5b' yapabilirsin.
    model_name = "qwen2.5-7b"
    model = manager.catalog.get_model(model_name)
    
    if model is None:
        print(f"HATA: '{model_name}' kataloğunda bulunamadı!")
        return

    print(f"'{model_name}' ayarlanıyor (İlk indirme biraz zaman alabilir)...")
    model.download()
    model.load()
    
    # 3. Soruyu sor
    print("Model başarıyla yüklendi! Test mesajı gönderiliyor...\n")
    client = model.get_chat_client()
    
    response = client.complete_chat([
        {"role": "system", "content": "Sen yardımcı bir yapay zeka asistanısın. Kısa ve öz Türkçe cevap ver."},
        {"role": "user", "content": "Merhaba, ilk yardım projesi yapıyoruz. Hazır mısın?"}
    ])
    
    print("Model Yanıtı:")
    print(response.choices[0].message.content)

if __name__ == "__main__":
    main()