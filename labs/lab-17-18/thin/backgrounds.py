"""Восстановить фрагменты CarDD из официального локального архива."""

from pathlib import Path
import argparse
import io
import csv
from zipfile import ZipFile
from PIL import Image

ROOT = Path(__file__).resolve().parent


def restore(archive, output):
    with open(ROOT / "bg/patches.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 436 or len({r["id"] for r in rows}) != 436:
        raise ValueError("Ожидалось 436 уникальных идентификаторов")
    with ZipFile(archive) as z:
        # Ищем каталог COCO независимо от внешней папки в ZIP.
        files = {
            name.split("CarDD_COCO/")[-1]: name
            for name in z.namelist()
            if "CarDD_COCO/" in name
        }
        for row in rows:
            split, k = row["split"], row["id"]
            if split not in ("train", "val") or not k.isdigit():
                raise ValueError(row)
            path = f"{split}2017/{k}.jpg"
            if path not in files:
                raise ValueError(f"В архиве отсутствует CarDD_COCO/{path}")
            im = Image.open(io.BytesIO(z.read(files[path]))).convert("RGB")
            im.thumbnail((768, 768), Image.Resampling.LANCZOS)
            # Первый эксперимент сохранял уменьшенное фото в JPEG до вырезания окна.
            # Повторяем это преобразование в памяти для совпадения пикселей.
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=95, subsampling=0)
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
            x, y = int(row["x"]), int(row["y"])
            if not (0 <= x <= im.width - 224 and 0 <= y <= im.height - 224):
                raise ValueError(k)
            (output / split).mkdir(parents=True, exist_ok=True)
            im.crop((x, y, x + 224, y + 224)).save(output / split / f"{k}.png")
    print("Восстановлено фонов", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "bg")
    args = parser.parse_args()
    restore(args.archive, args.output)
