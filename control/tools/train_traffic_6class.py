#!/usr/bin/env python3
"""Train only the imported labeled traffic dataset; no ROS or vehicle commands."""
import argparse,collections,hashlib,json,os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path(__file__).resolve().parents[1]/'.cache/ultralytics'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=20);ap.add_argument('--batch',type=int,default=8);ap.add_argument('--image-size',type=int,default=640);args=ap.parse_args()
    import torch,yaml
    from ultralytics import YOLO,settings
    settings.update({'sync':False})
    torch.set_num_threads(2)
    root=Path(__file__).resolve().parents[1];dataset=root/'data/traffic_dataset_6class'
    cfg=yaml.safe_load((dataset/'data.yaml').read_text());entries=[];repeats=collections.Counter()
    for path in sorted((dataset/'train/images').glob('*.jpg')):
        label=dataset/'train/labels'/(path.stem+'.txt')
        classes={int(row.split()[0])for row in label.read_text().splitlines()if row.strip()}
        repeat=6 if 4 in classes else 3 if 5 in classes else 1
        entries.extend([str(path)]*repeat);repeats[repeat]+=1
    manifest=dataset/'train_balanced.txt';manifest.write_text('\n'.join(entries)+'\n')
    cfg['train']=str(manifest);balanced=dataset/'data_balanced.yaml';balanced.write_text(yaml.safe_dump(cfg,sort_keys=False))
    output=root/'training/traffic_6class';output.mkdir(parents=True,exist_ok=True)
    (output/'input_manifest.json').write_text(json.dumps(dict(dataset=str(dataset),original_training_images=sum(repeats.values()),training_samples=len(entries),repeat_histogram=dict(repeats),class_names=cfg['names'],validation_limit='val/test contain red, yellow, green only; no held-out arrow/combined class score'),indent=2))
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU is required for this training run')
    model=YOLO(str(root/'training/yolo11n.pt'))
    model.train(data=str(balanced),epochs=args.epochs,imgsz=args.image_size,batch=args.batch,device=0,workers=2,
        project=str(root/'training'),name='traffic_6class',exist_ok=True,pretrained=True,seed=42,
        patience=8,cache=False,amp=True,plots=True,save=True,close_mosaic=5,
        hsv_h=0.,hsv_s=.15,hsv_v=.2,fliplr=0.,flipud=0.,degrees=0.,scale=.2,translate=.05,mosaic=.3,
        verbose=False)
    best=output/'weights/best.pt';trained=YOLO(str(best))
    results=trained.val(data=str(balanced),split='test',device=0,batch=args.batch,imgsz=args.image_size,
        project=str(root/'training'),name='traffic_6class_test',exist_ok=True,plots=True,verbose=False)
    per_class={cfg['names'][int(cls)]:dict(map50=float(results.box.ap50[i]),map50_95=float(results.box.ap[i]))for i,cls in enumerate(results.box.ap_class_index)}
    report=dict(weights=str(best),weights_sha256=hashlib.sha256(best.read_bytes()).hexdigest(),test_metrics={k:float(v)for k,v in results.results_dict.items()},
        held_out_classes=per_class,not_evaluated=['left_only','left_and_green','red_yellow'],torch=torch.__version__,gpu=torch.cuda.get_device_name(0))
    (output/'evaluation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    import shutil
    deploy=root/'models/traffic_6class';deploy.mkdir(parents=True,exist_ok=True)
    shutil.copy2(best,deploy/'best.pt');shutil.copy2(output/'evaluation.json',deploy/'evaluation.json')
    (deploy/'class_names.json').write_text(json.dumps(cfg['names'],indent=2))

if __name__=='__main__':main()
