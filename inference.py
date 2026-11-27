"""Inference for the supplied MRDenseNet joblib bundle (research prototype)."""
import os
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

MODEL_FILE = Path(__file__).resolve().parent / 'mrdensenet_yonetmelik_modeli.joblib'
BACKBONES = {'MobileNetV2': 1280, 'ResNet50': 2048, 'DenseNet201': 1920}
COMBINATIONS = {
    'F1_MobileNetV2': ('MobileNetV2',),
    'F2_ResNet50': ('ResNet50',),
    'F3_DenseNet201': ('DenseNet201',),
    'F4_Mob_Res': ('MobileNetV2', 'ResNet50'),
    'F5_Mob_Dense': ('MobileNetV2', 'DenseNet201'),
    'F6_Res_Dense': ('ResNet50', 'DenseNet201'),
    'F7_Tumu': ('MobileNetV2', 'ResNet50', 'DenseNet201'),
}


def load_bundle(path=MODEL_FILE):
    # Only load the developer's own trusted file: joblib is pickle-based.
    bundle = joblib.load(path)
    required = {'sinif_isimleri', 'id_to_sinif', 'secili_modeller', 'secilen_strateji'}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError('Model dosyası beklenen yapıda değil.')
    strategy = bundle['secilen_strateji']
    if strategy.get('tip') != 'imv' or len(strategy['top_modeller']) != strategy['m']:
        raise ValueError('Beklenmeyen oylama stratejisi.')
    for name, method in strategy['top_modeller']:
        part = bundle['secili_modeller'][name]
        n = sum(BACKBONES[b] for b in COMBINATIONS[name])
        idx = np.asarray(part['secili_idx'])
        if part['scaler'].n_features_in_ != n or idx.ndim != 1 or np.any(idx < 0) or np.any(idx >= n):
            raise ValueError(f'{name}: özellik boyutları uyuşmuyor.')
        if part[method].n_features_in_ != len(idx):
            raise ValueError(f'{name}: sınıflandırıcı boyutu uyuşmuyor.')
    return bundle


def make_extractors(bundle):
    # TensorFlow is imported only for image inference, not model inspection/tests.
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
    import tensorflow as tf
    from tensorflow.keras.applications import mobilenet_v2, resnet50, densenet
    factories = {
        'MobileNetV2': (mobilenet_v2.MobileNetV2, mobilenet_v2.preprocess_input),
        'ResNet50': (resnet50.ResNet50, resnet50.preprocess_input),
        'DenseNet201': (densenet.DenseNet201, densenet.preprocess_input),
    }
    needed = {b for name, _ in bundle['secilen_strateji']['top_modeller'] for b in COMBINATIONS[name]}
    # 224px and Keras ImageNet weights are explicit assumptions: not serialized in joblib.
    return {name: (factory(weights='imagenet', include_top=False,
                           input_shape=(224, 224, 3), pooling='avg'), preprocess)
            for name, (factory, preprocess) in factories.items() if name in needed}


def image_features(image, extractors):
    from PIL import Image, ImageOps
    image = ImageOps.exif_transpose(image).convert('RGB')
    # Keras load_img defaults to nearest; original resize setting is not known.
    batch = np.asarray(image.resize((224, 224), Image.Resampling.NEAREST), dtype=np.float32)[None, ...]
    features = {}
    for name, (network, preprocess) in extractors.items():
        x = preprocess(batch.copy())
        vec = np.asarray(network(x, training=False)).reshape(1, -1)
        if vec.shape != (1, BACKBONES[name]) or not np.isfinite(vec).all():
            raise ValueError(f'{name}: geçersiz özellik vektörü {vec.shape}.')
        features[name] = vec
    return features


def predict_features(bundle, features):
    votes = []
    for name, method in bundle['secilen_strateji']['top_modeller']:
        part = bundle['secili_modeller'][name]
        x = np.concatenate([np.asarray(features[b]).reshape(1, -1) for b in COMBINATIONS[name]], axis=1)
        x = part['scaler'].transform(x)
        x = x[:, part['secili_idx']]
        label = int(part[method].predict(x)[0])
        votes.append({'model': name, 'classifier': method.upper(), 'label': bundle['id_to_sinif'][label]})
    counts = Counter(v['label'] for v in votes)
    winner, count = counts.most_common(1)[0]
    # Do not invent a tie-breaking algorithm not stored in the bundle.
    return {'label': winner if count > len(votes) / 2 else None,
            'votes': votes, 'counts': dict(counts), 'total': len(votes), 'agreement': count}
