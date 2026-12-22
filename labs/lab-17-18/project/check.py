import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
BODY = set((ROOT / 'data/body.txt').read_text().split())


# вычисляет общий Dice по всем снимкам
def score(rows):
    overlap = sum(int(r['tp']) for r in rows)
    area = sum(int(r['gt']) + int(r['pred']) for r in rows)
    return 2 * overlap / area


# читает таблицу результатов
def read(name):
    with (RESULTS / name).open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


# сверяет метрики с сохранёнными результатами
def check():
    expected = json.loads((RESULTS/'results.json').read_text())
    for name, result in expected.items():
        rows = read(name + '.csv')
        close = [r for r in rows if r['id'] in BODY]
        if len(set(r['id'] for r in rows)) != 374 or len(close) != 110:
            raise ValueError('Нарушен состав теста')
        for key, part in [('body', close), ('all', rows)]:
            if abs(score(part) - result[key]['dice']) > 1e-8:
                raise ValueError(name)
        print(name, '110 / 374:', round(score(close), 6), round(score(rows), 6))
    table = json.loads((RESULTS/'card_results.json').read_text())
    if set(table) != BODY:
        raise ValueError('Другой набор фотографий')
    for tag in ['base', 'unet', 'combined']:
        parts = [dict(pred=d[tag]['pixels'], gt=d[tag]['gt'], tp=d[tag]['tp'])
                 for d in table.values()]
        fp = sum(r['gt'] == 0 and r['pred'] >= 16 for r in parts)
        print(tag, 'Dice:', round(score(parts), 6), 'FP16:', fp)
        for group, n in [('old', 12), ('new', 6)]:
            a = [r for r in read('lines.csv') if r['split'] == group
                 and r['method'] == tag and r['coverage']]
            if len(a) != n:
                raise ValueError('Проверьте число линий')
            print(group, 'покрытие с допуском и точное, %:',
                  *[round(100*mean(float(r[key]) for r in a), 2)
                    for key in ['coverage', 'exact']])
    chips = read('../chips/scores.csv')
    if len(chips) != 123:
        raise ValueError('Проверьте число масок сколов')
    print('Paint chip, исходная модель:', round(score([dict(gt=r['truth'], pred=r['pred'],
                                          tp=r['intersection']) for r in chips]), 6))
    unet = read('../chips/unet/after.csv')
    if len(unet) != 123:
        raise ValueError('Проверьте число масок U-Net')
    rows = [dict(gt=r['gt'], pred=r['pixels'], tp=r['tp']) for r in unet]
    print('Paint chip, U-Net:', round(score(rows), 6))


if __name__ == '__main__':
    check()
