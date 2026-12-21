"""Подбор порога готовой пары Hc + S только по валидационным крупным планам."""
import json
import numpy as np
from PIL import Image
from train import WORK, HERE, measure
from models import load_models
from predict import open_rgb, probabilities

if __name__ == "__main__":
    models = load_models(WORK)
    files = [WORK / "data" / "val" / (k + ".jpg")
             for k in (HERE / "val.txt").read_text().split()]
    hist = np.zeros((2, 101), dtype=np.int64)
    for start in range(0, len(files), 4):
        part = files[start:start+4]
        predictions = probabilities(models, [open_rgb(f) for f in part])
        for f, p in zip(part, predictions):
            mask = np.asarray(Image.open(f.with_name(f.stem + "_mask.png"))) > 0
            index = (100 * p).astype(np.int32) + 101 * mask
            hist += np.bincount(index.ravel(), minlength=202).reshape(2, 101)
    result = measure(hist[None])
    print(result)
    (WORK / "threshold.json").write_text(json.dumps(result, indent=2))
