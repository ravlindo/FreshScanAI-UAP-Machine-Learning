"""Two classifiers taking RGB floats in [0,255]; outputs are logits."""
import tensorflow as tf
from .config import CLASSES

L = tf.keras.layers

def build_cnn(size):
    inputs = L.Input((size,size,3), name='image')
    x = L.Rescaling(1./255)(inputs)
    for filters in (32, 64, 128):
        x = L.Conv2D(filters, 3, padding='same', use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.Activation('relu')(x)
        x = L.MaxPooling2D()(x)
    x = L.Conv2D(192, 3, padding='same', activation='relu', name='last_conv')(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(.3)(x)
    outputs = L.Dense(len(CLASSES), name='logits')(x)
    return tf.keras.Model(inputs, outputs, name='custom_cnn')

def build_efficientnet(size, weights='imagenet'):
    inputs = L.Input((size,size,3), name='image')
    base = tf.keras.applications.EfficientNetB0(include_top=False, weights=weights, input_tensor=inputs)
    # Use flat graph so Grad-CAM can address top_activation directly.
    for layer in base.layers:
        layer.trainable = False
    x = L.GlobalAveragePooling2D()(base.output)
    x = L.Dropout(.3)(x)
    outputs = L.Dense(len(CLASSES), name='logits')(x)
    return tf.keras.Model(inputs, outputs, name='efficientnet_b0')

def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')])
    return model
