import sys,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from freshscan.inference import decode_upload,overlay

def test_image_helpers():
    b=io.BytesIO();Image.new('RGB',(12,12),'green').save(b,'PNG');b.seek(0)
    image=decode_upload(b)
    assert image.size==(12,12)
    assert overlay(image,np.ones((3,3))).startswith('data:image/png;base64,')
