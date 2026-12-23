"""Compute test metrics and save actual plots; never synthesize results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, ConfusionMatrixDisplay
from .config import CLASSES, LABELS

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

def evaluate(model, dataset, rows, output, key, history, seconds):
    truth = np.asarray([label for _,label in rows])
    logits = model.predict(dataset, verbose=1)
    pred = logits.argmax(axis=1)
    p,r,f,_ = precision_recall_fscore_support(truth,pred,average='macro',zero_division=0)
    cm = confusion_matrix(truth,pred,labels=range(len(CLASSES)))
    result = {'accuracy': float(accuracy_score(truth,pred)), 'precision_macro':float(p),'recall_macro':float(r),'f1_macro':float(f), 'test_count':len(truth), 'training_seconds':round(seconds,2),'parameters':model.count_params(), 'confusion_matrix':cm.tolist(), 'report':classification_report(truth,pred,labels=range(len(CLASSES)),target_names=list(CLASSES),output_dict=True,zero_division=0)}
    write_json(output/f'{key}_metrics.json', result)
    write_json(output/f'{key}_history.json', history)
    fig, ax = plt.subplots(figsize=(9,7))
    ConfusionMatrixDisplay(cm,display_labels=[LABELS[c] for c in CLASSES]).plot(ax=ax,cmap='Greens',xticks_rotation=35,colorbar=False)
    ax.set_title(key + ' — test set')
    fig.tight_layout(); fig.savefig(output/f'{key}_confusion.png', dpi=130); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    for ax, metric in zip(axes, ('accuracy','loss')):
        ax.plot(history[metric], label='Train'); ax.plot(history['val_'+metric],label='Validation'); ax.set_title(metric); ax.set_xlabel('Epoch (0-based)'); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output/f'{key}_curves.png',dpi=130); plt.close(fig)
    return result
