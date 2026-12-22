import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

import thin


# проверяет маски на реальных снимках при одном пороге
def test(weights, data, output):
    thin.device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(3)
    model, _ = thin.load(weights)
    web = thin.base / "web"
    lines = json.loads((web / "lines.json").read_text())
    ids = (data / "body.txt").read_text().split()
    assert len(lines) == 18 and len(ids) == len(set(ids)) == 110
    rows = []
    for key in list(lines) + ids:
        if key in lines:
            group = lines[key]["group"]
            photo = Image.open(web / (key + ".png")).convert("RGB")
            base = thin.read_mask(web / (key + "_base.png"))
            mask = Image.new("L", photo.size)
            ImageDraw.Draw(mask).line(list(map(tuple, lines[key]["line"])), fill=1)
            truth = np.asarray(mask) > 0
        else:
            group = "card"
            photo = Image.open(data / "test" / (key + ".jpg")).convert("RGB")
            base = thin.read_mask(data / "base" / (key + ".png"))
            truth = thin.read_mask(data / "test" / (key + "_mask.png"))
        fine = thin.predict(model, 90, photo)
        assert fine.shape == truth.shape == base.shape
        for name, pred in [("base", base), ("unet", fine), ("combined", base | fine)]:
            rows.append([group, key, name, truth.sum(), pred.sum(), (truth & pred).sum()])
    with output.open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["group", "id", "method", "gt", "pixels", "tp"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=thin.base.parent / "data")
    args = parser.parse_args()
    test(args.weights, args.data, args.output)
