# CE491 Damage AI V2

Mevcut eğitilmiş joblib değişmedi. V2 deneysel aday sıralamasını ve opsiyonel ölçüm filtresini ekler. Yeni eğitim veya doğrulanmış doğruluk artışı değildir.

## Güncelleme
ZIP'i aç. Mevcut GitHub deposunda app.py, inference.py ve README.md dosyalarını aynı konuma yükleyerek eski dosyaların üzerine yaz. Diğer dosyalar değişmedi. Python 3.11, main file path app.py (ana dizin). Streamlit otomatik günceller; gerekirse Reboot app. Klasör adında boşluk kullanma. Yeni repo için bütün dosyaları ana dizine koy; ZIP'i doğrudan yükleme.

## Karar mantığı
- Kayıtlı üç KNN'nin eski oyları görünür. Her sınıf için aynı üç en yakın eğitim komşusunun ortalama Manhattan uzaklığı hesaplanır. Grup medyanına bölünen uzaklıktan 1/(1+d/medyan) puanı elde edilir. Üç grubun eşit ağırlıklı ortalaması kullanılır. Puan olasılık değildir, kalibre edilmemiştir. Tam eşitlikte daha ağır aday seçilir; sıva sınıfı yapısal hasar derecesi değildir.
- Yalnız deprem kaynaklı eğilme/kesme beton çatlağı doğrulanmış ve ölçülmüşse filtre uygulanır: 0 < w <= 0.5: A/B/C/D; 0.5 < w <= 3: B/C/D; w > 3: C/D. Daha ciddi fiziksel bulgular küçük çatlak nedeniyle elenmez. 0 veya eksik ölçüm filtre uygulanmadığı anlamına gelir. Bu, kullanıcının istediği deneysel minimum-sınıf filtresidir; tam yönetmelik değildir. Sıva çatlağının genişliğine uygulanmaz.
- Opsiyonel D ölçütü doğrulaması kullanıcının/mühendisin girdisidir, otomatik görüntü tespiti değildir. Yalnız doğrulanmış D ölçütünde D adayını seçer.
- Her zaman bir aday gösterilir, ama bütün sonuçlar uzman doğrulaması gerektirir. Bina güvenliği/oturulabilirlik kararı vermez.

## Sınırlamalar
Orijinal eğitim kodu bulunamadı; Keras ImageNet, 224x224, nearest resize, model başına preprocess ve global average pooling önceki sürümle aynı varsayımlardır. Bu nedenle görüntü özellikleri eğitimdekilerle eşleşmeyebilir. Fiziksel hasar belirtilerini otomatik ayırt eden yeni bir ağ eğitilmedi. Bağımsız test yapılmadan V2'nin daha doğru olduğu iddia edilemez. Joblib dosyası yalnız güvenilir kaynaktan yüklenmelidir. CNN ağırlıkları ilk kullanımda ağdan indirilir.

## Yerel kullanım
Python 3.11 ortamında: `pip install -r requirements.txt`, ardından `streamlit run app.py`.
