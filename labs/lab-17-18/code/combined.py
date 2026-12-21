"""Двухцветный прогноз царапин на фотографии в исходном размере."""
import argparse
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from predict import open_rgb, segment, load_models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'thin'))
import thin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('combined'))
    args = parser.parse_args()
    photo = open_rgb(args.image)
    base = segment(load_models(), [photo])[0]
    thin.device = 'cpu'
    net, threshold = thin.load(ROOT / 'thin/thin.pt')
    lines = thin.predict(net, threshold, photo)
    args.out.mkdir(exist_ok=True, parents=True)
    # Обе исходные маски сохраняются. В объединении пиксель учитывается один раз.
    for name, mask in [('base', base), ('thin', lines), ('mask', base | lines)]:
        Image.fromarray(mask.astype(np.uint8) * 255).save(args.out / (name + '.png'))
    # В местах пересечения сохраняем цвет ансамбля.
    result = photo.copy()
    for mask, color in [(base, '#00ffe1'), (lines & ~base, '#ff95ed')]:
        layer = Image.new('RGB', photo.size, color)
        result.paste(layer, mask=Image.fromarray(mask.astype(np.uint8) * 186))
    result.save(args.out / 'overlay.png')
    print('Hc + S:', int(base.sum()), 'добавлено U-Net:', int((lines & ~base).sum()))


if __name__ == '__main__':
    main()
