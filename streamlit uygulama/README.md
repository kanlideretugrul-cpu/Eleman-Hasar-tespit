# CE491 – Damage AI | Streamlit test uygulaması

Bu paket, gönderilen `mrdensenet_yonetmelik_modeli.joblib` dosyasını yeniden eğitim yapmadan test etmek için hazırlanmıştır. Model dosyası paketin içinde yer alır.

## GitHub ve Streamlit Community Cloud
1. ZIP'i bilgisayarda bir klasöre çıkar.
2. GitHub'da yeni bir repository oluştur (örneğin `ce491-model-test`). Modelin eğitim verilerinden türetilen özellikleri içerdiğini unutma; paylaşım iznini kontrol et, gerekirse private repository kullan.
3. Repository'nin ana dizinine `app.py`, `inference.py`, `requirements.txt`, `mrdensenet_yonetmelik_modeli.joblib`, `README.md` ve isteğe bağlı `.streamlit/config.toml` dosyalarını yükle. ZIP'in kendisini yükleme.
4. https://share.streamlit.io/ adresinde GitHub ile giriş yap. Create app / Deploy a public app (veya mevcut repo ile deploy seçeneği) üzerinden repository'yi, `main` branch'ini ve `app.py` yolunu seç. Advanced settings bölümünde Python 3.11 seç (3.12 de uyumludur). Deploy'a bas.
5. Uygulama açılınca fotoğraf yükle, istersen ölçülen çatlak genişliğini gir, Fotoğrafı analiz et düğmesine bas.

İlk analizde Keras, üç ImageNet CNN ağırlığını dış ağdan indirir (yaklaşık 175 MB toplam; ağ erişimi ve yeterli RAM gerekir). Daha sonraki analizlerde modeller bellekte önbelleğe alınır. Streamlit Cloud kaynak sınırları nedeniyle dağıtım veya ilk analiz başarısız olabilir; bu durumda yerelde çalıştırılabilir.

## Yerel çalıştırma (Windows, Python 3.11)
Klasör içinde PowerShell veya CMD aç:

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

## Model içeriği ve bilinen sınırlamalar
- Joblib: `sinif_isimleri`, `id_to_sinif`, `secili_modeller`, `secilen_strateji` anahtarları. Scikit-learn eğitim sürümü 1.6.1.
- Seçilen IMV stratejisi: F5_Mob_Dense KNN, F3_DenseNet201 KNN, F7_Tumu KNN. Her birinde saklanan StandardScaler, özellik indeksleri ve eğitilmiş KNN aynen kullanılır.
- Birleştirme sırası modeldeki scaler ortalamaları üzerinden kontrol edilmiştir: MobileNetV2 → ResNet50 → DenseNet201; alt gruplar bu sırayı korur.
- CNN ağırlıkları, framework, görüntü boyutu, resize ve preprocess ayarları joblib içinde yok. Çalışan bir deneme hattı için Keras ImageNet, 224×224 RGB, nearest resize, her CNN'in kendi preprocess_input fonksiyonu ve global average pooling seçildi. Bunlar orijinal eğitim koduyla doğrulanmadan modelin fotoğraflardaki gerçek performansı değerlendirilmemelidir. Orijinal eğitim notebook'u varsa `inference.py` içindeki make_extractors ve image_features fonksiyonları onunla eşleştirilmelidir; yeniden eğitim zorunlu değildir.
- IMV'nin özgün eşitlik çözümü saklanmadığından üç oy farklıysa sonuç kararsız olarak gösterilir. Oy sayısı güven olasılığı değildir.
- Çatlak genişliği bir opsiyonel mühendis girdisidir; saklanan KNN/SVM boyutları yalnızca görüntü özelliklerini kapsar. Genişliğin hasar sınıfını değiştirecek bir kural motoru bu modelde bulunmaz. Yanlış bir yönetmelik kuralı uydurulmaması için genişlik yalnızca görüntülenir ve JSON çıktısına eklenir.
- Tek fotoğraf / tek eleman sınıflandırmasıdır. Bina hasar sınıfı, taşıyıcı güvenlik, oturulabilirlik veya resmi hasar tespiti kararı değildir.
- Joblib pickle tabanlıdır; sadece kendi güvendiğin modeli çalıştır. Uygulama ziyaretçilerinden model dosyası kabul etmez.

## Test durumu
Model dosyasının okunması, özellik boyutları, kayıtlı ölçekleme ve KNN oylaması gerçek model üzerinden kontrol edildi. Bu ortamda TensorFlow ve Streamlit kurulmadığı ve CNN ağırlıkları olmadığı için gerçek bir fotoğrafla uçtan uca çalışma ve Cloud deployment doğrulanmadı.
