"""Discover Kaggle folders, audit images, deduplicate, and create fixed splits."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from .config import CLASSES

EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}

def _class_folders(folder):
    return {p.name.lower(): p for p in folder.iterdir() if p.is_dir()}

def discover(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'Folder dataset tidak ditemukan: {root}')
    candidates = [root, *sorted(p for p in root.rglob('*') if p.is_dir() and p.name.lower() == 'train')]
    for p in candidates:
        parent = p.parent if p.name.lower() == 'train' else p
        folders = _class_folders(parent)
        if {'train', 'test'} <= folders.keys():
            train, test = folders['train'], folders['test']
            if all(set(CLASSES) <= _class_folders(x).keys() for x in (train, test)):
                return train, test
    raise ValueError('Tidak ditemukan pasangan train/test dengan enam folder kelas Kaggle. Ekstrak ZIP dataset terlebih dahulu.')

def prepare(root, seed=42, val_fraction=.2):
    train_root, test_root = discover(root)
    seen = {}
    stats = Counter()
    rejected = []
    records = {'test': [], 'train': []}
    # Keep official test first; any identical image in train is excluded.
    for split, folder in [('test', test_root), ('train', train_root)]:
        folders = _class_folders(folder)
        for idx, label in enumerate(CLASSES):
            for path in sorted(folders[label].rglob('*')):
                if not path.is_file() or path.suffix.lower() not in EXTS:
                    continue
                stats[f'{split}_found'] += 1
                try:
                    with Image.open(path) as raw:
                        im = ImageOps.exif_transpose(raw).convert('RGB')
                        digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    stats['invalid'] += 1
                    rejected.append({'path': str(path), 'reason': 'invalid image'})
                    continue
                if digest in seen:
                    old_split, old_label = seen[digest]
                    if old_label != idx:
                        # Refuse ambiguous exact pixels rather than keeping a misleading label.
                        raise ValueError(f'Gambar identik dengan label berbeda: {path}. Periksa label dataset.')
                    stats['duplicate'] += 1
                    if old_split != split:
                        stats['cross_split_duplicate'] += 1
                    rejected.append({'path': str(path), 'reason': 'exact pixel duplicate'})
                    continue
                seen[digest] = (split, idx)
                records[split].append((str(path), idx))
    train = records['train']
    test = records['test']
    if set(y for _, y in train) != set(range(len(CLASSES))) or set(y for _, y in test) != set(range(len(CLASSES))):
        raise ValueError('Train/test harus mencakup semua kelas setelah audit.')
    train, val = train_test_split(train, test_size=val_fraction, random_state=seed, stratify=[y for _, y in train])
    splits = {'train': train, 'validation': val, 'test': test}
    audit = {'seed': seed, 'validation_fraction_of_train': val_fraction, 'audit': dict(stats), 'rejected': rejected,
             'counts': {k: {c: sum(y == i for _, y in rows) for i,c in enumerate(CLASSES)} for k,rows in splits.items()}}
    return splits, audit

def make_dataset(rows, size, batch, training=False, seed=42, augment=False):
    import numpy as np
    import tensorflow as tf
    paths, labels = zip(*rows)
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if training:
        ds = ds.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)
    def read(path):
        with Image.open(path.decode('utf-8')) as raw:
            image = ImageOps.exif_transpose(raw).convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.float32)
    def decode(path, label):
        image = tf.numpy_function(read, [path], tf.float32)
        image.set_shape((size, size, 3))
        return image, tf.cast(label, tf.int32)
    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    if training and augment:
        aug = tf.keras.Sequential([tf.keras.layers.RandomFlip('horizontal', seed=seed), tf.keras.layers.RandomRotation(.05, seed=seed+1)], name='train_augmentation')
        ds = ds.map(lambda x,y: (aug(x, training=True), y), num_parallel_calls=1)
    return ds.prefetch(tf.data.AUTOTUNE)
