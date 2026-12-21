"""Отдельные ветви и ансамбль на тех же 18 внешних фотографиях."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from predict import probabilities, load_models, open_rgb

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'thin/web'


def compare(out):
    out.mkdir(exist_ok=True, parents=True)
    models = load_models()
    lines = json.loads((WEB / 'lines.json').read_text())
    val = json.loads((ROOT / 'results/lock.json').read_text())['val']
    rows = []
    for key, info in lines.items():
        photo = open_rgb(WEB / (key + '.png'))
        # Каждая ветвь включает отражение. Пороги взяты из валидации CarDD.
        h, s = [probabilities([m], [photo])[0] for m in models]
        maps = {'Hc_flip': h, 'S_flip': s, 'Hc+S_flip': (h + s) / 2}
        ref = Image.new('L', photo.size)
        ImageDraw.Draw(ref).line(list(map(tuple, info['line'])), fill=1)
        target = np.asarray(ref) > 0
        for tag, prob in maps.items():
            th = val[tag]['th']
            mask = (100 * prob).astype(np.uint8) >= th
            Image.fromarray(mask).save(out / (key + '_' + tag + '.png'))
            # Точное покрытие одной линии. Другие дефекты могут быть не размечены.
            rows.append([key, tag, th, int(mask.sum()), int(target.sum()),
                         int(mask[target].sum()), round(100 * mask[target].mean(), 2)])
    with (out / 'scores.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id','model','threshold_pct','pixels','line','hit','exact_pct'])
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('output/comparison'))
    compare(parser.parse_args().out)
