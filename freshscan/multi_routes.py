"""Multi-fruit page and API, with browser-scoped, bounded SQLite history."""
import json
import secrets
import sqlite3
import time
import re
import csv
import io
from datetime import datetime, timezone
from flask import Blueprint, render_template, request, jsonify, make_response, Response
from PIL import UnidentifiedImageError, Image
from .config import ROOT
from .inference import decode_upload
from .multi import FruitDetector, DetectorUnavailable, inspect_image, supported_objects, agrees_on_kind

COOKIE = 'freshscan_v3_id'
HISTORY_LIMIT = 200

def register_multi(app, predictor, detector=None):
    bp = Blueprint('multi', __name__)
    detector = detector or FruitDetector()
    db = ROOT / 'instance' / 'freshscan_v3.sqlite3'

    def connect():
        db.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(db, timeout=15)
        con.execute('CREATE TABLE IF NOT EXISTS scans (id INTEGER PRIMARY KEY, owner TEXT NOT NULL, time TEXT NOT NULL, payload TEXT NOT NULL)')
        con.execute('CREATE INDEX IF NOT EXISTS scans_owner ON scans(owner,id)')
        return con

    def owner():
        value = request.cookies.get(COOKIE, '')
        return value if re.fullmatch(r'[a-f0-9]{64}', value) else None

    def save_history(token, payload):
        summary = {k:payload[k] for k in ('total','counts','det_conf','cls_conf','elapsed_ms','source')}
        summary['objects'] = [{k:o[k] for k in ('id','fruit','state','det_conf','results')} for o in payload['objects']]
        for obj in summary['objects']:
            obj['results'] = [{k:r[k] for k in ('key','label','confidence')} for r in obj['results']]
        stamp = datetime.now(timezone.utc).isoformat()
        con = connect()
        try:
            with con:
                cursor = con.execute('INSERT INTO scans(owner,time,payload) VALUES(?,?,?)',(token,stamp,json.dumps(summary)))
                con.execute('DELETE FROM scans WHERE owner=? AND id NOT IN (SELECT id FROM scans WHERE owner=? ORDER BY id DESC LIMIT ?)',(token,token,HISTORY_LIMIT))
                con.execute('DELETE FROM scans WHERE id NOT IN (SELECT id FROM scans ORDER BY id DESC LIMIT 10000)')
                return cursor.lastrowid
        finally:
            con.close()

    def read_history(token):
        con = connect()
        try:
            return [{'id':row[0],'time':row[1],**json.loads(row[2])} for row in con.execute('SELECT id,time,payload FROM scans WHERE owner=? ORDER BY id DESC LIMIT ?',(token,HISTORY_LIMIT))]
        finally:
            con.close()

    @bp.get('/multi')
    def index():
        res = make_response(render_template('multi.html',ready=predictor.ready(),weights_ready=detector.weights.is_file()))
        if not owner():
            res.set_cookie(COOKIE,secrets.token_hex(32),max_age=365*24*3600,httponly=True,samesite='Strict',secure=request.is_secure)
        return res

    @bp.post('/api/multi/predict')
    def predict():
        if not predictor.ready():
            return jsonify(error='Model klasifikasi belum lengkap di artifacts/.'),503
        upload = request.files.get('image')
        if upload is None or not upload.filename:
            return jsonify(error='Pilih gambar terlebih dahulu.'),400
        try:
            det = float(request.form.get('det_conf',.5)); cls = float(request.form.get('cls_conf',.65))
            if not (.35 <= det <= .95 and .5 <= cls <= .99):
                raise ValueError()
            image = decode_upload(upload.stream)
        except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError):
            return jsonify(error='Gambar atau ambang confidence tidak valid.'),400
        # Bound memory on a shared/local CPU; the UI uploads at most 1280 px.
        if max(image.size)>1600:
            return jsonify(error='Resolusi pemindaian maksimal 1600 piksel per sisi.'),400
        source = request.form.get('source','upload')
        if source not in ('upload','camera','auto'):
            source = 'upload'
        start = time.perf_counter()
        try:
            payload = inspect_image(image,detector,predictor,det,cls)
        except DetectorUnavailable as exc:
            return jsonify(error=str(exc)),503
        except Exception:
            app.logger.exception('Multi-fruit inference failed')
            return jsonify(error='Deteksi gagal. Periksa terminal server.'),500
        payload.update(source=source, elapsed_ms=round((time.perf_counter()-start)*1000), saved=False)
        if request.form.get('save')=='1' and owner():
            try:
                payload['history_id']=save_history(owner(),payload)
                payload['saved']=True
            except sqlite3.Error:
                app.logger.exception('SQLite history failed')
                payload['history_warning']='Prediksi berhasil, tetapi riwayat gagal disimpan.'
        return jsonify(payload)

    @bp.post('/api/multi/explain')
    def explain():
        if not predictor.ready():
            return jsonify(error='Model klasifikasi belum lengkap.'),503
        try:
            upload = request.files['image']
            image = decode_upload(upload.stream)
            threshold = float(request.form['det_conf'])
            bbox = json.loads(request.form['bbox'])
            if not (.35 <= threshold <= .95) or max(image.size)>1600 or not isinstance(bbox,list) or len(bbox)!=4 or any(type(x) is not int for x in bbox):
                raise ValueError()
        except (KeyError,ValueError,OSError,UnidentifiedImageError,Image.DecompressionBombError):
            return jsonify(error='Gambar atau posisi buah tidak valid.'),400
        try:
            # Revalidate the selected box against the original frame, never trust an arbitrary crop.
            obj = next((o for o in supported_objects(image,detector,threshold) if o['bbox']==bbox),None)
            if obj is None:
                return jsonify(error='Objek tidak terverifikasi. Pindai ulang gambar.'),422
            results = predictor.predict(image.crop(tuple(obj['bbox'])))
            if not agrees_on_kind(obj['kind'],results):
                return jsonify(error='Jenis buah belum terverifikasi.'),422
            return jsonify(results=results)
        except DetectorUnavailable as exc:
            return jsonify(error=str(exc)),503
        except Exception:
            app.logger.exception('Grad-CAM failed')
            return jsonify(error='Grad-CAM gagal. Periksa log server.'),500

    @bp.get('/api/multi/history')
    def history():
        res=jsonify(scans=read_history(owner()) if owner() else [])
        res.headers['Cache-Control']='no-store'
        return res

    @bp.delete('/api/multi/history')
    def clear():
        token = owner()
        if token:
            con = connect()
            try:
                with con: con.execute('DELETE FROM scans WHERE owner=?',(token,))
            finally: con.close()
        return jsonify(ok=True)

    @bp.get('/api/multi/history.csv')
    def export():
        buf=io.StringIO(); writer=csv.writer(buf)
        writer.writerow(['waktu_utc','scan_id','sumber','total','segar','busuk','perlu_tinjau','objek','jenis_yolo','status','confidence_yolo','cnn','confidence_cnn','efficientnet','confidence_efficientnet'])
        for scan in read_history(owner()) if owner() else []:
            base=[scan['time'],scan['id'],scan['source'],scan['total'],scan['counts']['fresh'],scan['counts']['rotten'],scan['counts']['uncertain']]
            if not scan['objects']: writer.writerow(base+['']*8)
            for obj in scan['objects']:
                r={x['key']:x for x in obj['results']}
                writer.writerow(base+[obj['id'],obj['fruit'],obj['state'],obj['det_conf'],r['cnn']['label'],r['cnn']['confidence'],r['efficientnet']['label'],r['efficientnet']['confidence']])
        return Response('\ufeff'+buf.getvalue(),mimetype='text/csv',headers={'Content-Disposition':'attachment; filename=freshscan-multi-history.csv','Cache-Control':'no-store'})

    app.register_blueprint(bp)
