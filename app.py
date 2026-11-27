import hashlib
import io
import json
import threading

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from inference import load_bundle, make_extractors, image_features, predict_features

st.set_page_config(page_title='CE491 | Damage AI V2', page_icon='🏗️', layout='centered')
LABELS = {'O':'O','A':'A','B':'B','C':'C','D':'D','Siva_catlagi':'Sıva çatlağı'}
def display_label(label):
    return LABELS.get(label, label)

@st.cache_resource(show_spinner=False)
def get_bundle():
    return load_bundle()

@st.cache_resource(show_spinner=False)
def get_extractors():
    return make_extractors(get_bundle()), threading.Lock()

st.title('CE491 | Damage AI V2')
st.caption('MRDenseNet · Deneysel sınıf sıralaması + mühendis girdisi')
st.warning('Araştırma prototipi. Tahminler doğrulanmamıştır; bina güvenliği veya kullanım kararı için kullanılamaz.')
with st.sidebar:
    st.header('V2 karar yöntemi')
    st.write('Kayıtlı üç KNN korunur. Her sınıfın en yakın üç eğitim örneğinin ortalama uzaklığı ile yeni bir aday puanı hesaplanır. Üç özellik grubuna eşit ağırlık verilir.')
    st.write('Puan bir olasılık değildir. Eğitimle aynı CNN ön işleme henüz doğrulanmadı. Yeni puanlama bağımsız testte değerlendirilmedi.')
    st.write('Çatlak filtresi deneysel, kısmi bir mühendislik kuralıdır; tam yönetmelik uygulaması değildir.')
try:
    bundle = get_bundle()
except Exception as exc:
    st.error(f'Model yüklenemedi: {exc}')
    st.stop()

uploaded = st.file_uploader('1. Eleman fotoğrafı', type=['jpg','jpeg','png','webp'])
image = None
photo_bytes = None
if uploaded is not None:
    try:
        photo_bytes = uploaded.getvalue()
        if len(photo_bytes) > 15 * 1024 * 1024:
            raise ValueError('Fotoğraf 15 MB sınırını aşıyor.')
        with Image.open(io.BytesIO(photo_bytes)) as raw:
            if raw.width * raw.height > 40_000_000:
                raise ValueError('Fotoğraf çözünürlüğü çok yüksek.')
            image = ImageOps.exif_transpose(raw).convert('RGB')
        st.image(image, caption='Yüklenen fotoğraf', use_container_width=True)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        st.error(f'Fotoğraf açılamadı: {exc}')

st.subheader('2. Çatlak genişliği (opsiyonel)')
known = st.checkbox('Deprem kaynaklı eğilme/kesme beton çatlağının genişliği ölçüldü (sıva çatlağı değil)')
width = None
if known:
    width = st.number_input('Maksimum beton çatlak genişliği (mm)', min_value=0.0, value=None, step=0.1, format='%.3f', placeholder='Örn. 6.0')
st.caption('Ölçülmediyse boş bırak. 0 mm hasarsızlık anlamına gelmez ve filtreyi etkinleştirmez. 3 mm üzerindeki doğrulanmış beton çatlağı C/D adaylarını bırakır.')
with st.expander('İsteğe bağlı mühendis doğrulaması'):
    st.caption('Bu bilgi fotoğraftan otomatik tespit edilmez. Yalnız yerinde değerlendirme veya yetkin mühendis doğrulaması varsa işaretle.')
    d_confirmed = st.checkbox('D sınıfı fiziksel hasar ölçütünün sağlandığı doğrulandı (ör. çekirdek beton ezilmesi / donatı kopması ile ilgili ölçütler)')

request_key = (hashlib.sha256(photo_bytes).hexdigest(), width, d_confirmed) if image is not None else None
if st.button('Fotoğrafı analiz et', type='primary', use_container_width=True, disabled=image is None):
    st.session_state.pop('analysis', None)
    try:
        with st.spinner('Görüntü özellikleri ve sınıf uzaklıkları hesaplanıyor…'):
            extractors, lock = get_extractors()
            with lock:
                result = predict_features(bundle, image_features(image, extractors), width, d_confirmed)
        st.session_state['analysis'] = (request_key, result)
    except Exception as exc:
        st.error(f'Analiz tamamlanamadı: {exc}')

saved = st.session_state.get('analysis')
if saved and saved[0] == request_key and request_key is not None:
    result = saved[1]
    st.divider()
    st.subheader('3. Analiz sonucu')
    c1,c2 = st.columns(2)
    c1.metric('Nihai aday sınıf', display_label(result['label']))
    c2.metric('Sadece görüntü adayı', display_label(result['raw_label']))
    if result['rule_override']:
        st.info('Nihai aday, kullanıcının D ölçütü doğrulamasına dayanıyor; otomatik tespit değildir.')
    st.warning('Mühendis doğrulaması gerekli. Görüntü ön işleme ve yeni puanlama henüz bağımsız doğrulanmadı.')
    if result['agreement'] == 1:
        st.warning('Özgün üç KNN arasında çoğunluk yok. Yine de mesafe sıralamasından bir aday gösteriliyor.')
    if result['label'] == 'Siva_catlagi':
        st.info('Sıva çatlağı adayı taşıyıcı elemanda hasar olmadığını kanıtlamaz.')
    if result['reasons']:
        st.write('**Uygulanan filtre:** ' + ' '.join(result['reasons']))
    else:
        st.write('**Uygulanan filtre:** Yok; yalnız görüntü sıralaması.')
    st.write('**İzinli adaylar:** ' + ', '.join(display_label(k) for k in result['allowed']))
    st.write('**Girilen genişlik:** ' + (f'{width:.3f} mm' if width is not None else 'Girilmedi'))
    st.subheader('4. Sınıf benzerlik puanları')
    rows = [{'Sınıf':display_label(k), 'Benzerlik puanı':round(result['scores'][k],4), 'Filtre': 'Aday' if k in result['allowed'] else 'Elendi'} for k in sorted(result['scores'], key=result['scores'].get, reverse=True)]
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption('0–1 aralığında göreli uzaklık tabanlı puan. Güven yüzdesi, doğruluk veya sınıf olasılığı değildir. Tam eşitlikte daha ağır sınıf araştırma adayı seçilir.')
    st.subheader('5. Orijinal model kararları')
    st.dataframe([{'Özellik grubu':v['model'],'Yöntem':v['classifier'],'Tahmin':display_label(v['label'])} for v in result['votes']], hide_index=True, use_container_width=True)
    st.caption(f"Özgün oy uyumu: {result['agreement']}/{result['total']}. V2 aday seçimi orijinal oylamadan ayrıdır.")
    report = {'version':'2.0','dosya':uploaded.name,'catlak_genisligi_mm':width,'d_kriteri_kullanici_dogrulamasi':d_confirmed,'on_isleme_dogrulandi':False,'bagimsiz_test_dogrulandi':False,'arastirma_prototipi':True,**result}
    st.download_button('Sonucu JSON olarak indir', json.dumps(report, ensure_ascii=False, indent=2), 'damage_ai_v2_sonuc.json', 'application/json', use_container_width=True)
st.divider()
st.caption('CE491 Graduation Project · Araştırma prototipi V2')
