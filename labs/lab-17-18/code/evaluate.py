"""Пересчёт метрик из фотографий и эталонных масок CarDD."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from models import HERE, WEIGHTS, load_models
from predict import open_rgb, segment


def aggregate(rows):
    # Сначала складываем площади по кадрам. Среднее по кадрам выводим отдельно.
    gt = sum(r["gt"] for r in rows)
    pred = sum(r["pred"] for r in rows)
    tp = sum(r["tp"] for r in rows)
    positive = [r["dice"] for r in rows if r["gt"]]
    return dict(n=len(rows), positive=len(positive), dice=2*tp / max(gt+pred, 1),
                iou=tp / max(gt+pred-tp, 1), precision=tp / max(pred, 1),
                recall=tp / max(gt, 1), positive_mean=sum(positive)/max(len(positive), 1),
                miss=positive.count(0),
                fp16=sum(r["gt"] == 0 and r["pred"] >= 16 for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent / "data")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, default=Path("output"))
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--body-only", action="store_true", help="Только 110 крупных планов")
    parser.add_argument("--threshold", type=int, default=49, choices=range(1, 100),
                        metavar="1..99", help="Порог в процентах по валидации")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Размер пакета должен быть положительным")
    body = set((args.data / "body.txt").read_text().split())
    files = sorted((args.data / "test").glob("*.jpg"))
    if args.body_only:
        files = [f for f in files if f.stem in body]
    if (len(body) != 110 or len(files) != (110 if args.body_only else 374)
            or not body.issubset({f.stem for f in files})):
        raise ValueError("Проверьте состав папки test и список body.txt")
    models = load_models(args.weights)
    rows = []
    for i in range(0, len(files), args.batch):
        part = files[i:i+args.batch]
        photos = [open_rgb(f) for f in part]
        for f, p in zip(part, segment(models, photos, args.threshold)):
            # В учебной копии метки равны 0 или 1, допускаем также маски 0/255.
            y = np.asarray(Image.open(f.with_name(f.stem + "_mask.png"))) > 0
            if y.shape != p.shape:
                raise ValueError(f"Маска не совпадает с размерами {f.name}")
            gt, pred, tp = int(y.sum()), int(p.sum()), int((p & y).sum())
            rows.append(dict(id=f.stem, gt=gt, pred=pred, tp=tp,
                             dice=2*tp/(gt+pred) if gt+pred else None))
        print(f"Обработано {len(rows)}/{len(files)}", flush=True)
    summary = {"body": aggregate([r for r in rows if r["id"] in body])}
    if not args.body_only:
        summary["all"] = aggregate(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(summary, indent=2)
    (args.out / "metrics.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
