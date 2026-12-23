"""Train both models using identical splits and save the best validation checkpoint."""
import argparse
import csv
import time
from pathlib import Path
from freshscan.config import ARTIFACTS, CLASSES

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data')
    parser.add_argument('--output', type=Path, default=ARTIFACTS)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--augment', action='store_true', help='Optional online train-only augmentation')
    parser.add_argument('--no-pretrained', action='store_true', help='Only for offline smoke tests; not transfer learning')
    args=parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.size < 32:
        parser.error('epochs/batch >= 1, size >= 32')
    import tensorflow as tf
    from freshscan.data import prepare, make_dataset
    from freshscan.models import build_cnn, build_efficientnet, compile_model
    from freshscan.evaluation import evaluate, write_json
    tf.keras.utils.set_random_seed(args.seed)
    for device in tf.config.list_physical_devices('GPU'):
        try: tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError: pass
    out=args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    splits,audit=prepare(args.data,args.seed)
    write_json(out/'dataset_audit.json',audit)
    with (out/'split_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['split','path','class'])
        for split,rows in splits.items():
            writer.writerows((split,path,CLASSES[y]) for path,y in rows)
    print('Distribusi setelah audit:', audit['counts'])
    if sum(map(len,splits.values()))<3000:
        print('PERINGATAN: data unik kurang dari minimum UAP 3000; jangan gunakan hasil ini sebagai eksperimen final.')
    write_json(out/'metadata.json', {'classes':list(CLASSES),'image_size':args.size,'seed':args.seed,'augment':args.augment,'pretrained':not args.no_pretrained,'gradcam_layers':{'cnn':'last_conv','efficientnet':'top_activation'}})
    # Clear prior results to prevent mixing two experiments.
    for key in ('cnn','efficientnet'):
        for suffix in ('.keras','_metrics.json','_history.json','_confusion.png','_curves.png'):
            (out/f'{key}{suffix}').unlink(missing_ok=True)
    (out/'comparison.json').unlink(missing_ok=True)
    results={}
    for key in ('cnn','efficientnet'):
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(args.seed)
        train=make_dataset(splits['train'],args.size,args.batch,True,args.seed,args.augment)
        val=make_dataset(splits['validation'],args.size,args.batch)
        test=make_dataset(splits['test'],args.size,args.batch)
        model=build_cnn(args.size) if key=='cnn' else build_efficientnet(args.size,None if args.no_pretrained else 'imagenet')
        compile_model(model,1e-3)
        callbacks=[tf.keras.callbacks.ModelCheckpoint(str(out/f'{key}.keras'),monitor='val_loss',save_best_only=True),tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=4,restore_best_weights=False),tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=2,min_lr=1e-6)]
        started=time.perf_counter()
        hist=model.fit(train,validation_data=val,epochs=args.epochs,callbacks=callbacks,verbose=1).history
        elapsed=time.perf_counter()-started
        best=tf.keras.models.load_model(out/f'{key}.keras',compile=False)
        results[key]=evaluate(best,test,splits['test'],out,key,hist,elapsed)
    write_json(out/'comparison.json',results)
    print('Selesai:',out)

if __name__=='__main__': main()
