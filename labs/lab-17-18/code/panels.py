"""Иллюстрации для отчёта. Масштаб и кадрирование одинаковы для всех методов."""
import csv
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'thin/web'
DATA = ROOT / 'results/comparison'
# Границы фрагмента в пикселях. В вычислении метрик участвует весь кадр.
BOXES = {'05': (0,160,1000,560), 'n01': (700,160,1400,440),
         '11': (0,100,709,510), '09': (0,430,2560,1660),
         '179801': (0,310,899,700), 'n05': (60,370,540,578)}


def main():
    lines = json.loads((WEB / 'lines.json').read_text())
    with (DATA / 'scores.csv').open() as f:
        scores = {(r['id'],r['model']):float(r['exact_pct']) for r in csv.DictReader(f)}
    try:
        font = ImageFont.truetype('Arial Bold.ttf', 29)
    except OSError:
        font = ImageFont.load_default(size=29)
    for k, box in BOXES.items():
        im = Image.open(WEB / (k+'.png')).convert('RGB')
        width = 840
        height = round(width*(box[3]-box[1])/(box[2]-box[0]))
        canvas = Image.new('RGB',(width*2+12,2*(height+50)),'white')
        draw = ImageDraw.Draw(canvas)
        for j,(tag,name) in enumerate([('', 'Разметка'),('Hc_flip','Hc'),
                                     ('S_flip','S'),('Hc+S_flip','Hc + S')]):
            if j == 0:
                panel = im.copy()
                pts = list(map(tuple, lines[k]['line']))
                # Контур утолщён только для печати. Эталон при оценке имеет ширину 1 пиксель.
                t = max(2, round(5*(box[2]-box[0])/width))
                ImageDraw.Draw(panel).line(pts, fill='black',width=t+2)
                ImageDraw.Draw(panel).line(pts, fill='#ffde33',width=t)
            else:
                mask = Image.open(DATA / (k+'_'+tag+'.png')).convert('L')
                color = Image.new('RGB',im.size,(0,235,216))
                panel = Image.composite(Image.blend(im,color,0.82),im,mask)
                name += ('   %.2f %%' % scores[k,tag]).replace('.',',')
            x,y = (j%2)*(width+12),(j//2)*(height+50)
            draw.text((x+width//2,y+22),name,font=font,fill='black',anchor='mm')
            canvas.paste(panel.crop(box).resize((width,height), Image.Resampling.LANCZOS),(x,y+45))
        canvas.save(ROOT / 'examples' / ('compare_'+k+'.jpg'),quality=96,subsampling=0)


if __name__ == '__main__':
    main()
