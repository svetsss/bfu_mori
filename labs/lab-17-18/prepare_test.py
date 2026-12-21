"""Подготовить из локального архива CarDD уменьшенные тестовые фото и маски."""
import argparse
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageDraw

def prepare(archive, target):
    target.mkdir(exist_ok=True, parents=True)
    with ZipFile(archive) as z:
        suffix = 'annotations/instances_test2017.json'
        roots = [p[:-len(suffix)] for p in z.namelist() if p.endswith(suffix)]
        if len(roots) != 1:
            raise ValueError("Нужен один раздел CarDD_COCO с instances_test2017.json")
        root = roots[0]
        meta = json.loads(z.read(root + suffix))
        category = next(c['id'] for c in meta['categories'] if c['name'] == 'scratch')
        # На одном кадре может быть несколько полигонов одной категории.
        polygons = defaultdict(list)
        for obj in meta['annotations']:
            if obj['category_id'] == category:
                polygons[obj['image_id']].extend(obj['segmentation'])
        if len(meta['images']) != 374:
            raise ValueError("Ожидалось 374 тестовых изображения CarDD")
        for r in meta['images']:
            key = f"{int(r['id']):06d}"
            im = Image.open(io.BytesIO(z.read(root + 'test2017/' + key + '.jpg'))).convert('RGB')
            if im.size != (r['width'], r['height']):
                raise ValueError(key)
            mask = Image.new('L', im.size)
            draw = ImageDraw.Draw(mask)
            for polygon in polygons[r['id']]:
                draw.polygon(polygon, fill=1)
            # Фото интерполируем плавно, для маски сохраняем только значения 0 и 1.
            im.thumbnail((768, 768), Image.Resampling.LANCZOS)
            mask = mask.resize(im.size, Image.Resampling.NEAREST)
            im.save(target / (key + '.jpg'), quality=95, subsampling=0)
            mask.save(target / (key + '_mask.png'))
    print('Готово 374 пары в', target)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    prepare(parser.parse_args().archive, Path(__file__).resolve().parent / 'data/test')
