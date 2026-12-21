"""Эксперимент с масками сколов. Для --check нужны только NumPy и Pillow."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent


def read_mask(path):
    with Image.open(path) as image:
        return np.array(image.convert("L")) > 0


def check():
    """Проверяем каждую пару PNG и получаем один Dice по всему тесту."""
    total_truth = total_pred = common = positive = miss = 0
    with (ROOT / "scores.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 123 or len({r["id"] for r in rows}) != 123:
        raise ValueError("Нарушен состав теста")
    for row in rows:
        key = row["id"] + ".png"
        truth = read_mask(ROOT / "truth" / key)
        pred = read_mask(ROOT / "pred" / key)
        if truth.shape != pred.shape:
            raise ValueError(key)
        gt, pr, tp = int(truth.sum()), int(pred.sum()), int((truth & pred).sum())
        if (gt, pr, tp) != tuple(int(row[n]) for n in ("truth", "pred", "intersection")):
            raise ValueError(f"{key} — расхождение с CSV")
        if (gt + pr and float(row["dice"]) != 2 * tp / (gt + pr)) or (
                gt + pr == 0 and row["dice"]):
            raise ValueError(f"{key} — неверный Dice")
        total_truth += gt
        total_pred += pr
        common += tp
        positive += gt > 0
        miss += gt > 0 and tp == 0
    # Вклад каждого изображения пропорционален сумме площадей двух масок.
    dice = 2 * common / (total_truth + total_pred)
    print(f"Кадров {len(rows)}, со сколами {positive}, без пересечения {miss}")
    print(f"Эталон {total_truth}, прогноз {total_pred}, пересечение {common}, Dice {dice:.6f}")


def predict(path, output):
    import torch

    # Порядок каналов и нормализация совпадают с ветвью H.
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    small = image.resize((352, 352), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(small)).float()
    x = (x - torch.tensor([123.675, 116.28, 103.53])) / torch.tensor([58.395, 57.12, 57.375])
    model = torch.jit.load(str(ROOT / "chip.pt"), map_location="cpu").eval()
    with torch.inference_mode():
        probability = model(x.permute(2, 0, 1).contiguous().unsqueeze(0))[0].numpy()
    # Сначала интерполируем непрерывное поле, затем применяем порог валидации.
    full = Image.fromarray(probability).resize(image.size, Image.Resampling.BILINEAR)
    mask = np.array(full) * 100 >= 59
    if output.exists():
        raise FileExistsError(f"Файл уже существует. Выберите другой путь через --out: {output}")
    Image.fromarray(mask).save(output, format="PNG")
    print(f"Выделено {mask.sum()} пикселей. Маска сохранена в {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="сверить 123 пары масок")
    mode.add_argument("--image", type=Path, help="фотография кузова")
    parser.add_argument("--out", type=Path, default=Path("chip_mask.png"))
    args = parser.parse_args()
    if args.check:
        check()
    else:
        predict(args.image, args.out)
