"""FreshScan AI web application. Uploaded photos are processed in memory."""
import json
import os
from flask import Flask, render_template, request, jsonify, send_from_directory
from PIL import UnidentifiedImageError, Image
from freshscan.config import ARTIFACTS, MODELS
from freshscan.inference import Predictor, decode_upload

app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=8*1024*1024
predictor=Predictor(ARTIFACTS)

from freshscan.multi_routes import register_multi
from freshscan.multi import FruitDetector, DetectorUnavailable, inspect_single
detector = FruitDetector()
register_multi(app, predictor, detector=detector)

@app.get('/')
def index():
    return render_template('index.html', ready=predictor.ready() and detector.weights.is_file(), weights_ready=detector.weights.is_file())

@app.get('/evaluation')
def evaluation():
    path=ARTIFACTS/'comparison.json'
    results=json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    audit_path=ARTIFACTS/'dataset_audit.json'
    audit=json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.is_file() else None
    return render_template('evaluation.html',results=results,models=MODELS,audit=audit)

@app.get('/plots/<name>')
def plot(name):
    if name not in {f'{key}_{suffix}.png' for key in MODELS for suffix in ('confusion','curves')}:
        return jsonify(error='Tidak ditemukan.'),404
    return send_from_directory(ARTIFACTS,name)

@app.get('/health')
def health():
    return jsonify(status='ok', models_ready=predictor.ready())

@app.post('/api/predict')
def predict():
    if not predictor.ready(): return jsonify(error='Model belum lengkap. Jalankan train.py terlebih dahulu.'),503
    file=request.files.get('image')
    if file is None or not file.filename: return jsonify(error='Pilih gambar terlebih dahulu.'),400
    try:
        image=decode_upload(file.stream)
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError):
        return jsonify(error='Gambar tidak valid. Gunakan JPG, PNG, atau WEBP (maks. 20 MP).'),400
    try:
        payload=inspect_single(image, detector, predictor)
    except DetectorUnavailable as exc:
        return jsonify(error=str(exc)),503
    except Exception:
        app.logger.exception('Inference failed')
        return jsonify(error='Prediksi gagal. Periksa log server dan file model.'),500
    return jsonify(payload)

@app.errorhandler(413)
def too_large(error):
    return jsonify(error='Ukuran unggahan maksimum 8 MB.'),413

if __name__=='__main__':
    app.run(host='127.0.0.1',port=int(os.environ.get('PORT',5000)),debug=False)
