import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from freshscan.config import CLASSES
from freshscan.data import discover,prepare

def test_split(tmp_path):
    root=tmp_path/'dataset'
    for split,n,offset in [('train',10,0),('test',3,100)]:
        for i,c in enumerate(CLASSES):
            folder=root/split/c;folder.mkdir(parents=True)
            for j in range(n):
                Image.new('RGB',(10,10),(i*35,j+offset,20)).save(folder/f'{j}.png')
    # Cross-split duplicate, excluded from train.
    (root/'train'/CLASSES[0]/'duplicate.png').write_bytes((root/'test'/CLASSES[0]/'0.png').read_bytes())
    assert discover(tmp_path)==(root/'train',root/'test')
    splits,audit=prepare(tmp_path)
    assert len(splits['train'])==48 and len(splits['validation'])==12 and len(splits['test'])==18
    assert audit['audit']['cross_split_duplicate']==1
    assert all(len(set(y for _,y in rows))==6 for rows in splits.values())
