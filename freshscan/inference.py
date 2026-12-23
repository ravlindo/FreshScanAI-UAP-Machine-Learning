"""Load trained models, predict probabilities, and explain the top class."""
import base64
import io
import json
import threading
import numpy as np
from PIL import Image, ImageOps
from .config import ARTIFACTS, CLASSES, LABELS, MODELS

class Predictor:
    def __init__(self, directory=ARTIFACTS):
        self.directory=directory
        self.lock=threading.RLock()
        self.models={}
        self.grad_models={}
        self.signature=None
    def ready(self):
        return all((self.directory/f).is_file() for f in ('metadata.json','cnn.keras','efficientnet.keras','comparison.json'))
    def _load(self):
        import tensorflow as tf
        files=[self.directory/f for f in ('metadata.json','cnn.keras','efficientnet.keras')]
        signature=tuple(p.stat().st_mtime_ns for p in files)
        if self.signature==signature: return
        meta=json.loads(files[0].read_text(encoding='utf-8'))
        if tuple(meta['classes'])!=CLASSES: raise ValueError('Urutan kelas model tidak cocok.')
        models={k:tf.keras.models.load_model(self.directory/f'{k}.keras',compile=False) for k in MODELS}
        grads={k:tf.keras.Model(m.inputs,[m.get_layer(meta['gradcam_layers'][k]).output,m.output]) for k,m in models.items()}
        self.meta,self.models,self.grad_models,self.signature=meta,models,grads,signature
    def predict(self, image):
        import tensorflow as tf
        with self.lock:
            self._load()
            size=int(self.meta['image_size'])
            resized=image.resize((size,size),Image.Resampling.BILINEAR)
            x=tf.convert_to_tensor(np.asarray(resized,dtype=np.float32)[None,...])
            results=[]
            for key,model in self.models.items():
                # Watch the input as backbone weights may all be frozen.
                with tf.GradientTape() as tape:
                    tape.watch(x)
                    features, logits=self.grad_models[key](x,training=False)
                    idx=tf.argmax(logits[0],output_type=tf.int32)
                    score=logits[0,idx]
                gradients=tape.gradient(score,features)
                if gradients is None: raise RuntimeError('Grad-CAM tidak dapat dihitung.')
                weights=tf.reduce_mean(gradients,axis=(1,2))
                heat=tf.nn.relu(tf.reduce_sum(features*weights[:,None,None,:],axis=-1))[0]
                heat=tf.math.divide_no_nan(heat,tf.reduce_max(heat)).numpy()
                prob=tf.nn.softmax(logits[0]).numpy()
                top=int(idx.numpy())
                results.append({'key':key,'model':MODELS[key],'label':LABELS[CLASSES[top]],'class':CLASSES[top], 'confidence':float(prob[top]),'probabilities':[{'label':LABELS[c],'score':float(prob[i])} for i,c in enumerate(CLASSES)], 'gradcam':overlay(image,heat), 'low_confidence':float(prob[top])<.65})
            return results

def overlay(image,heat):
    from matplotlib import colormaps
    base=image.copy(); base.thumbnail((650,650))
    mask=Image.fromarray(np.uint8(np.clip(heat,0,1)*255)).resize(base.size,Image.Resampling.BILINEAR)
    normalized=np.asarray(mask,dtype=np.float32)/255
    colors=np.asarray(colormaps['jet'](normalized)[...,:3])*255
    alpha=(normalized*.65)[...,None]
    blended=np.uint8(np.asarray(base)*(1-alpha)+colors*alpha)
    stream=io.BytesIO(); Image.fromarray(blended).save(stream,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode('ascii')

def decode_upload(stream):
    with Image.open(stream) as image:
        if image.format not in {'JPEG','PNG','WEBP'}: raise ValueError('Gunakan JPG, PNG, atau WEBP.')
        if image.width*image.height>20_000_000: raise ValueError('Resolusi maksimum 20 megapiksel.')
        return ImageOps.exif_transpose(image).convert('RGB')
