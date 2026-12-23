from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts'
CLASSES = ('freshapples', 'freshbanana', 'freshoranges', 'rottenapples', 'rottenbanana', 'rottenoranges')
LABELS = dict(zip(CLASSES, ('Apel segar', 'Pisang segar', 'Jeruk segar', 'Apel busuk', 'Pisang busuk', 'Jeruk busuk')))
MODELS = {'cnn': 'Custom CNN', 'efficientnet': 'EfficientNetB0'}
