"""YOLO localizes fruits; existing trained classifiers assess each crop."""
import math
import os
import threading
import numpy as np
from PIL import Image
from .config import ROOT, CLASSES, LABELS, MODELS

FRUITS = {46: ('banana', 'Pisang'), 47: ('apples', 'Apel'), 49: ('oranges', 'Jeruk')}
MAX_FRUITS = 16

class DetectorUnavailable(RuntimeError):
    pass

class FruitDetector:
    def __init__(self, weights=None):
        self.weights = weights or ROOT / 'yolo11n.pt'
        self.model = None
        self.lock = threading.RLock()

    def detect(self, image, threshold):
        with self.lock:
            if self.model is None:
                if not self.weights.is_file():
                    raise DetectorUnavailable('Bobot yolo11n.pt belum ada. Ikuti PANDUAN_V3.md.')
                try:
                    from ultralytics import YOLO
                except ImportError as e:
                    raise DetectorUnavailable('Ultralytics belum terpasang. Ikuti PANDUAN_V3.md.') from e
                self.model = YOLO(str(self.weights))
                # Require COCO labels rather than silently accepting arbitrary weights.
                if any(self.model.names.get(k) != expected for k, expected in ((46, 'banana'), (47, 'apple'), (49, 'orange'))):
                    self.model = None
                    raise DetectorUnavailable('Gunakan bobot YOLO11n detection COCO resmi.')
            result = self.model.predict(source=image, conf=threshold,
                                        iou=0.5, imgsz=640, max_det=100,
                                        device=os.getenv('FRESHSCAN_YOLO_DEVICE', 'cpu'), verbose=False)[0]
            if result.boxes is None:
                return []
            coords = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
        found = []
        w, h = image.size
        for b, score, cls in zip(coords, scores, classes):
            k = int(cls)
            if k not in FRUITS or not np.all(np.isfinite(b)) or not np.isfinite(score):
                continue
            x1, y1 = max(0, math.floor(b[0])), max(0, math.floor(b[1]))
            x2, y2 = min(w, math.ceil(b[2])), min(h, math.ceil(b[3]))
            if x2-x1 < 8 or y2-y1 < 8:
                continue
            found.append({'bbox': [x1,y1,x2,y2], 'kind': FRUITS[k][0], 'fruit': FRUITS[k][1], 'det_conf': float(score)})
        found = sorted(found, key=lambda item: item['det_conf'], reverse=True)[:MAX_FRUITS]
        return sorted(found, key=lambda item: (item['bbox'][1], item['bbox'][0]))


def batch_predict(predictor, crops):
    """Reuse the exact class mapping, resize and logits convention of V2.
    No Grad-CAM on automatic scans. A selected crop uses the original /api/predict.
    """
    if not crops:
        return []
    import tensorflow as tf
    with predictor.lock:
        predictor._load()
        size = int(predictor.meta['image_size'])
        arr = np.stack([np.asarray(c.resize((size,size), Image.Resampling.BILINEAR), dtype=np.float32) for c in crops])
        x = tf.convert_to_tensor(arr)
        rows = [[] for _ in crops]
        for key in MODELS:
            model = predictor.models[key]
            probs = tf.nn.softmax(model(x, training=False), axis=-1).numpy()
            if probs.shape != (len(crops), len(CLASSES)) or not np.all(np.isfinite(probs)):
                raise ValueError('Output model tidak valid.')
            for i, p in enumerate(probs):
                j = int(np.argmax(p))
                rows[i].append({'key':key,'model':MODELS[key], 'class':CLASSES[j], 'label':LABELS[CLASSES[j]],
                                'confidence':float(p[j]), 'probabilities':[{'label':LABELS[c],'score':float(p[t])} for t,c in enumerate(CLASSES)]})
    return rows


def decide(kind, predictions, threshold):
    """Abstain when the models disagree, disagree with detector type, or score low."""
    if len(predictions) != 2:
        return 'uncertain'
    a,b = predictions
    if a['class'] != b['class'] or min(a['confidence'], b['confidence']) < threshold:
        return 'uncertain'
    if a['class'] == 'fresh'+kind:
        return 'fresh'
    if a['class'] == 'rotten'+kind:
        return 'rotten'
    return 'uncertain'


ALLOWED_KINDS = {kind for kind, _ in FRUITS.values()}

def supported_objects(image, detector, threshold=.5):
    """Fail closed: only COCO apple, banana and orange detections are eligible."""
    return [o for o in detector.detect(image, threshold)
            if o['kind'] in ALLOWED_KINDS and o['det_conf'] >= threshold]


def agrees_on_kind(kind, predictions):
    return len(predictions) == 2 and all(
        p['class'] in ('fresh'+kind, 'rotten'+kind) for p in predictions)


def inspect_single(image, detector, predictor, threshold=.5):
    found = supported_objects(image, detector, threshold)
    if not found:
        return {'supported': False, 'results': [], 'message': 'Tidak terdeteksi apel, pisang, atau jeruk.'}
    if len(found) != 1:
        return {'supported': False, 'results': [], 'message': 'Lebih dari satu buah terdeteksi. Gunakan menu Multi-Fruit.'}
    obj = found[0]
    results = predictor.predict(image.crop(tuple(obj['bbox'])))
    if not agrees_on_kind(obj['kind'], results):
        return {'supported': False, 'results': [], 'message': 'Jenis buah belum terverifikasi. Coba foto yang lebih jelas.'}
    return {'supported': True, 'results': results, 'detected_fruit': obj['fruit'],
            'disagreement': results[0]['class'] != results[1]['class']}


def inspect_image(image, detector, predictor, det_conf=.5, cls_conf=.65, classify=batch_predict):
    found = supported_objects(image, detector, det_conf)
    crops = [image.crop(tuple(item['bbox'])) for item in found]
    predictions = classify(predictor, crops) if crops else []
    if len(predictions) != len(found):
        raise ValueError('Jumlah hasil klasifikasi tidak cocok.')
    counts = {'fresh':0, 'rotten':0, 'uncertain':0}
    accepted = []
    for item, pred in zip(found, predictions):
        if not agrees_on_kind(item['kind'], pred):
            continue
        state = decide(item['kind'], pred, cls_conf)
        item.update(id=len(accepted)+1, results=pred, state=state)
        accepted.append(item)
        counts[state] += 1
    return {'width':image.width,'height':image.height,'objects':accepted,'total':len(accepted),
            'counts':counts,'limit_reached':len(found)>=MAX_FRUITS,
            'det_conf':det_conf,'cls_conf':cls_conf}
