"""Прогноз Hc + S + Flip на произвольной фотографии."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from models import load_models, WEIGHTS


def open_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


@torch.inference_mode()
def probabilities(models, photos):
    # Усредняем вероятности после сигмоиды. Отражённую карту возвращаем
    # в исходную ориентацию до восстановления размеров фотографии.
    result = [np.zeros((im.height, im.width), dtype=np.float32) for im in photos]
    for net, size in models:
        rgb = np.stack([np.asarray(im.resize((size, size), Image.Resampling.BILINEAR))
                        for im in photos])
        x = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous().float()
        mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
        x = (x - mean) / std
        p = (net(x).sigmoid() + net(x.flip(3)).sigmoid().flip(2)) / 2
        for i, a in enumerate(p.numpy()):
            restored = Image.fromarray(a).resize(photos[i].size, Image.Resampling.BILINEAR)
            # Во время эксперимента карты каждой модели сохранялись в float16.
            result[i] += np.asarray(restored, dtype=np.float16).astype(np.float32) / len(models)
    return result


def segment(models, photos, threshold=49):
    # Порог выбрали на валидации. Не подбираем его под тестовую фотографию.
    return [(p * 100).astype(np.uint8) >= threshold for p in probabilities(models, photos)]


def save_result(photo, mask, out):
    out.mkdir(exist_ok=True, parents=True)
    binary = Image.fromarray(mask.astype(np.uint8) * 255)
    binary.save(out / "mask.png")
    tint = Image.new("RGB", photo.size, (0, 223, 210))
    overlay = Image.blend(photo, tint, 0.6)
    Image.composite(overlay, photo, binary).save(out / "overlay.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("output"))
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--threshold", type=int, default=49, choices=range(1, 100),
                        metavar="1..99", help="Порог в процентах по валидации")
    args = parser.parse_args()
    photo = open_rgb(args.image)
    mask = segment(load_models(args.weights), [photo], args.threshold)[0]
    save_result(photo, mask, args.out)
    print(f"Выделено {mask.sum()} из {mask.size} пикселей. Результат в {args.out}")


if __name__ == "__main__":
    main()
