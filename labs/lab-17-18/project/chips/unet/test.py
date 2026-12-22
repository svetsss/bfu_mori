from chipunet import UNet, predict, load, root, device
import torch
import json
import cv2 as cv
import numpy as np
import csv
import argparse


# вычисляет метрики по суммарным площадям
def summary(rows):
    total = sum(r['gt'] for r in rows)
    pred = sum(r['pixels'] for r in rows)
    tp = sum(r['tp'] for r in rows)
    pos = [r for r in rows if r['gt']]
    neg = [r for r in rows if not r['gt']]
    scratches = [r for r in neg if r['scratch']]
    return dict(images=len(rows), gt=total, pixels=pred, tp=tp,
                dice=2*tp/(total+pred), precision=tp/max(pred, 1), recall=tp/total,
                mean=float(np.mean([r['dice'] for r in pos])),
                misses=sum(r['tp']==0 for r in pos), empty=sum(r['pixels']==0 for r in pos),
                fp16=sum(r['pixels']>=16 for r in neg),
                scratch_fp16=sum(r['pixels']>=16 for r in scratches),
                scratch_hits=sum(r['scratch_hits'] for r in scratches))


# сравнивает две модели на исходном разбиении HITL
def evaluate(data, folder, out):
    out.mkdir(parents=True, exist_ok=False)
    choice = json.loads((folder/'selected.json').read_text())
    model = UNet().to(device)
    checkpoint = torch.load(folder/'unet.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state'])
    dest = out/'pred'
    dest.mkdir(exist_ok=True)
    test = load(data/'test')
    assert len(test)==123 and sum(bool(len(t[3])) for t in test)==42
    records = {'before': [], 'after': []}
    for (key, _, gt, _, _), prob in predict(model, test, choice['width'], choice['flip']):
        scratch = (cv.imread(str(data/'test'/(key+'_mask.png')), 0) & 1)>0
        old = cv.imread(str(root.parent/'pred'/(key+'.png')), 0)>0
        assert np.array_equal(gt, cv.imread(str(root.parent/'truth'/(key+'.png')), 0)>0)
        new = prob * 100 >= choice['th']
        assert cv.imwrite(str(dest/(key+'.png')), new.astype('uint8')*255)
        for name, m in [('before', old), ('after', new)]:
            tp = int((gt & m).sum())
            den = int(gt.sum()+m.sum())
            row = dict(id=key, gt=int(gt.sum()), pixels=int(m.sum()), tp=tp,
                       dice=2*tp/den if den else None, scratch=int(scratch.sum()),
                       scratch_hits=int((scratch & m).sum()))
            records[name].append(row)
            if key in ('0032','0048','0094'):
                print(name,row,flush=True)
    metrics = {k:summary(v) for k,v in records.items()}
    assert abs(metrics['before']['dice']-0.09713598408)<1e-8
    for name, rows in records.items():
        with open(out/(name+'.csv'),'w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    (out/'comparison.json').write_text(json.dumps(dict(config=choice,epoch=checkpoint['metrics']['epoch'],
                                                         metrics=metrics,rows=records),indent=2))
    print(metrics)


if __name__=='__main__':
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=root.parents[1]/'datasets/data')
    parser.add_argument('--run',type=Path,default=root/'after')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    evaluate(args.data, args.run, args.out)
