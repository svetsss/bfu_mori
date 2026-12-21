"""Подготовить обучающую и валидационную части из архива CarDD."""
import sys
from pathlib import Path
from PIL import Image,ImageDraw
from collections import defaultdict
import hashlib,io,zipfile,json
from concurrent.futures import ThreadPoolExecutor

archive = Path(sys.argv[1])
root = Path(__file__).resolve().parent / 'work/data'
prefix='CarDD_release/CarDD_COCO/'

def build():
    seen=set()
    hashes={}
    with zipfile.ZipFile(archive) as z, ThreadPoolExecutor(max_workers=4) as pool:
        for split,n in [('val',810),('train',2816)]:
            out=root/split
            out.mkdir(parents=True,exist_ok=True)
            data=json.loads(z.read(prefix+'annotations/instances_'+split+'2017.json'))
            assert any(c['name']=='scratch' and c['id']==2 for c in data['categories'])
            # Объединяем все полигоны класса scratch. Объекты других классов не размечаем.
            polys=defaultdict(list)
            for ann in data['annotations']:
                if ann['category_id']==2:
                    assert not ann['iscrowd']
                    polys[ann['image_id']].extend(ann['segmentation'])
            rows=data['images']
            assert len({r['id'] for r in rows})==len(rows)
            assert not seen.intersection(r['id'] for r in rows)
            seen.update(r['id'] for r in rows)
            assert len(rows)==n
            rows.sort(key=lambda r:r['id'])
            def convert(r):
                name=r['file_name']
                assert name==f"{r['id']:06}.jpg"
                im=Image.open(io.BytesIO(z.read(prefix+split+'2017/'+name))).convert('RGB')
                w,h=im.size
                assert (w,h)==(r['width'],r['height'])
                mask=Image.new('L',(w,h))
                draw=ImageDraw.Draw(mask)
                for pts in polys.get(r['id'],[]):
                    assert len(pts)>=6 and len(pts)%2==0
                    draw.polygon(pts,fill=1)
                # Размер маски должен совпасть с фото. Для двоичной маски — ближайший сосед.
                im.thumbnail((768,768),Image.Resampling.LANCZOS)
                mask=mask.resize(im.size,Image.Resampling.NEAREST)
                assert bool(mask.getbbox())==(r['id'] in polys)
                im.save(out/name,quality=95,subsampling=0)
                mask.save(out/(name[:-4]+'_mask.png'))
                return hashlib.sha256(im.tobytes()).digest()
            for digest in pool.map(convert,rows):
                assert hashes.setdefault(digest,split)==split
            print(split,len(rows),len(polys),flush=True)

if __name__ == '__main__':
    build()
