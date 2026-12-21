"""Иллюстрации для проверки. Белый цвет означает пиксель прогноза."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent

def mask(path):
    return np.asarray(Image.open(path).convert('L')) > 0

def row(photo, first, second, path):
    # Один масштаб для всех трёх панелей. Только для показа, не для метрик.
    im = Image.open(photo).convert('RGB')
    assert first.shape == second.shape == (im.height, im.width)
    canvas = Image.new('RGB', (1816, 430), 'white')
    for j, panel in enumerate([im, Image.fromarray(first), Image.fromarray(second)]):
        small = ImageOps.contain(panel.convert('RGB'), (600, 430), Image.Resampling.LANCZOS)
        canvas.paste(small, (608*j+(600-small.width)//2, (430-small.height)//2))
    canvas.save(path)

def main():
    out = ROOT/'examples'
    out.mkdir(exist_ok=True)
    for k in ['00','05','07','n04','n01','n02']:
        web = ROOT/'thin/web'
        a = mask(web/(k+'_base.png'))
        b = mask(ROOT/'results/web_unet'/(k+'.png'))
        row(web/(k+'.png'), a, a | b, out/(k+'.png'))
    for k in ['0032','0048','0094']:
        src = ROOT/'chips'
        row(src/'examples'/(k+'.png'),mask(src/'truth'/(k+'.png')),
            mask(src/'pred'/(k+'.png')),out/('chip_'+k+'.png'))

if __name__ == '__main__':
    main()
