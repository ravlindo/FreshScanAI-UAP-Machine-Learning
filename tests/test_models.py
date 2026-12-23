"""Optional TensorFlow smoke test; skips when TensorFlow is unavailable."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest

tf=pytest.importorskip('tensorflow')
from freshscan.models import build_cnn,build_efficientnet,compile_model

@pytest.mark.parametrize('key,build,layer',[('cnn',build_cnn,'last_conv'),('efficientnet',lambda s:build_efficientnet(s,None),'top_activation')])
def test_model_and_gradcam(key,build,layer):
    model=compile_model(build(64),1e-3)
    x=tf.random.uniform((2,64,64,3),0,255)
    model.train_on_batch(x,tf.constant([0,1]))
    grad_model=tf.keras.Model(model.inputs,[model.get_layer(layer).output,model.output])
    with tf.GradientTape() as tape:
        tape.watch(x);features,logits=grad_model(x,training=False);score=logits[0,0]
    assert logits.shape==(2,6)
    assert tape.gradient(score,features) is not None
