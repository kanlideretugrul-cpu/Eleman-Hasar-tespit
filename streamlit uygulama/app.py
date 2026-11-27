import io
import json
import threading

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from inference import load_bundle, make_extractors, image_features, predict_features

st.set_page_config(page_title='CE491 | Damage AI', page_icon='🏗️', layout='centered')

LABELS = {'O': 'O', 'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D', 'Siva_catlagi': 'Sıva çatlağı'}

def display_label(label):
    return LABELS.get(label, label) if label else 'Kararsız — çoğunluk yok'

@st.cache_resource(show_spinner=False)
def get_bundle():
    return load_bundle()

@st.cache_resource(show_spinner=False)
def get_extractors():
    return make_extractors(get_bundle()), threading.Lock()

st.title('CE491 | Damage AI')
st.caption('MRDenseNet tabanlı taşıyıcı eleman hasar sınıflandırması · Test prototipi')
st.info('Tek bir elemanın fotoğrafını yükle. Çatlak genişliğini biliyorsan mm cinsinden ekle.')

with st.sidebar:
    st.header('Model bilgisi')
    st.write('MobileNetV2 + ResNet50 + DenseNet201')
    st.write('Kayıtlı karar stratejisi: IMV / KNN')
    st.write('Sınıflar: O, A, B, C, D ve Sıva çatlağı')
    st.warning('Araştırma amaçlı prototip. Bina güvenliği veya kullanım kararı vermez.')
    with st.expander('Teknik sınırlamalar'):
        st.write('CNN ağırlıkları ve ön işleme ayarları joblib içinde yoktur. Bu uygulama Keras ImageNet, 224×224 RGB, nearest resize ve global average pooling varsayımlarını kullanır. Eğitim hattıyla eşleştiği doğrulanmalıdır.')
        st.write('Çatlak genişliği modele dahil edilmez. Çoğunluk çıkmazsa sonuç kararsız olarak gösterilir. Oy oranı, doğruluk veya kalibre edilmiş olasılık değildir.')

try:
    bundle = get_bundle()
except Exception as exc:
    st.error(f'Model yüklenemedi: {exc}')
    st.stop()

uploaded = st.file_uploader('1. Eleman fotoğrafı', type=['jpg', 'jpeg', 'png', 'webp'], key='photo')
image = None
photo_bytes = None
if uploaded is not None:
    try:
        photo_bytes = uploaded.getvalue()
        if len(photo_bytes) > 15 * 1024 * 1024:
            raise ValueError('Fotoğraf 15 MB sınırını aşıyor.')
        with Image.open(io.BytesIO(photo_bytes)) as raw:
            if raw.width * raw.height > 40_000_000:
                raise ValueError('Fotoğraf çözünürlüğü çok yüksek (en fazla 40 MP).')
            image = ImageOps.exif_transpose(raw).convert('RGB')
        st.image(image, caption='Yüklenen fotoğraf', use_container_width=True)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        st.error(f'Fotoğraf açılamadı: {exc}')

st.subheader('2. Çatlak genişliği (opsiyonel)')
known = st.checkbox('Çatlak genişliğini biliyorum')
width = None
if known:
    width = st.number_input('Ölçülen maksimum çatlak genişliği (mm)', min_value=0.0, value=0.0, step=0.1, format='%.3f')
st.caption('Ölçülmediyse boş bırak. Bu modelde genişlik bir kayıt alanıdır; tahmini değiştirmez.')

# Tie displayed results to the exact selected photo and optional measurement.
import hashlib
request_key = (hashlib.sha256(photo_bytes).hexdigest(), width) if image is not None else None
if st.button('Fotoğrafı analiz et', type='primary', use_container_width=True, disabled=image is None):
    st.session_state.pop('analysis', None)
    try:
        with st.spinner('Görüntü özellikleri çıkarılıyor ve model çalıştırılıyor… İlk kullanımda CNN ağırlıkları indirilir.'):
            extractors, lock = get_extractors()
            with lock:
                features = image_features(image, extractors)
                result = predict_features(bundle, features)
        st.session_state['analysis'] = (request_key, result)
    except Exception as exc:
        st.error(f'Analiz tamamlanamadı: {exc}')
        st.caption('İlk kullanım için ImageNet ağırlıklarına internet erişimi gerekir. Ayrıntılar README dosyasındadır.')

saved = st.session_state.get('analysis')
if saved and saved[0] == request_key and request_key is not None:
    result = saved[1]
    label = result['label']
    st.divider()
    st.subheader('3. Analiz sonucu')
    c1, c2 = st.columns(2)
    c1.metric('Tahmini hasar sınıfı', display_label(label))
    c2.metric('Model oy uyumu', f"{result['agreement']} / {result['total']}")
    if label is None:
        st.warning('Üç sınıflandırıcı farklı sınıflar üretti. Çoğunluk oluşmadı; mühendis incelemesi gerekli.')
    elif label == 'Siva_catlagi':
        st.info('Model sıva çatlağı sınıfına oy verdi. Taşıyıcı elemanda hasar olmadığını kanıtlamaz.')
    st.write('**Girilen çatlak genişliği:** ' + (f'{width:.3f} mm' if width is not None else 'Girilmedi'))
    st.write('**Sınıflandırıcı kararları**')
    st.dataframe([{'Özellik grubu': v['model'], 'Yöntem': v['classifier'], 'Tahmin': display_label(v['label'])} for v in result['votes']], hide_index=True, use_container_width=True)
    st.caption('Oy uyumu yalnızca üç sınıflandırıcının ne kadar anlaştığını gösterir. Model performansı veya güven olasılığı değildir.')
    report = {'dosya': uploaded.name, 'tahmini_sinif': label, 'catlak_genisligi_mm': width,
              'catlak_genisligi_tahminde_kullanildi': False, 'oylar': result['votes'],
              'oy_uyumu': result['agreement'], 'oy_sayisi': result['total'],
              'on_isleme_dogrulandi': False, 'arastirma_prototipi': True}
    st.download_button('Sonucu JSON olarak indir', data=json.dumps(report, ensure_ascii=False, indent=2), file_name='damage_ai_sonuc.json', mime='application/json', use_container_width=True)

st.divider()
st.caption('CE491 Graduation Project · Görüntü tabanlı eleman hasar derecelendirmesi')
