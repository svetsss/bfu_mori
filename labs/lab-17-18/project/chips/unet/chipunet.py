from pathlib import Path
import argparse, json, time
import cv2 as cv
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from models import Net

cv.setNumThreads(1)
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.set_num_threads(4)
root = Path(__file__).resolve().parent


# объединяет карты двух уровней после увеличения разрешения
class Up(nn.Module):
    # задаёт две свёртки декодера
    def __init__(self, cin, skip, channels):
        super().__init__()
        self.reduce = nn.Conv2d(cin, channels, 1)
        self.conv = nn.Sequential(nn.Conv2d(channels + skip, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU(),
                                  nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())

    # добавляет признаки энкодера к декодеру
    def forward(self, x, skip):
        up = F.interpolate(self.reduce(x), scale_factor=2, mode='nearest')
        return self.conv(torch.cat((up, skip), 1))


class UNet(nn.Module):
    # инициализирует энкодер весами модели H
    def __init__(self, initial=None):
        super().__init__()
        h = Net()
        if initial:
            h.load_state_dict(torch.load(initial, map_location='cpu', weights_only=True)['state'])
        self.enc = h.enc
        self.up = nn.ModuleList([Up(512, 256, 96), Up(96, 128, 64), Up(64, 64, 32), Up(32, 64, 16)])
        self.head = nn.Conv2d(16, 1, 1)

    # строит маску в разрешении входного фрагмента
    def forward(self, x):
        stem = self.enc[0]
        x = stem[2](stem[1](stem[0](x)))
        features = [x]
        x = stem[4](stem[3](x))
        features.append(x)
        for layer in self.enc[1:]:
            x = layer(x)
            features.append(x)
        for block, skip in zip(self.up, reversed(features[:-1])):
            x = block(x, skip)
        return F.interpolate(self.head(x), scale_factor=2, mode='bilinear', align_corners=False)[:, 0]


# загружает полноразмерные снимки и раздельные маски двух классов
def load(folder):
    rows = []
    for f in sorted(folder.glob('*_mask.png')):
        k = f.stem.split('_')[0]
        a = cv.cvtColor(cv.imread(str(folder / (k + '.png'))), cv.COLOR_BGR2RGB)
        m = cv.imread(str(f), 0)
        assert a.shape[:2] == m.shape and m.max() <= 3
        chip = (m & 2) > 0
        rows.append((k, a, chip, np.argwhere(chip), np.argwhere(m == 1)))
    return rows


# выбирает окно вокруг скола, царапины или случайного участка
def window(row, mode, rng, side=320):
    _, a, m, pos, scratch = row
    h, w = m.shape
    n = min(h, w, int(rng.uniform(224, 417)))
    if mode == 2:
        y, x = rng.integers(h - n + 1), rng.integers(w - n + 1)
    else:
        points = pos if mode == 0 else scratch
        cy, cx = points[rng.integers(len(points))]
        y, x = np.clip([cy, cx] - rng.integers(n // 6, 5 * n // 6, 2), 0, [h - n, w - n])
    image = cv.resize(a[y:y+n, x:x+n], (side, side))
    mask = cv.resize(m[y:y+n, x:x+n].astype('uint8'), (side, side), interpolation=cv.INTER_NEAREST)
    if rng.random() < .5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    if rng.random() < .25:
        image, mask = image[::-1], mask[::-1]
    return image, mask


# нормализует каналы RGB
def tensor(images):
    x = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).contiguous().float()
    mean = x.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
    std = x.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]
    return (x - mean) / std


# возвращает карты вероятностей в координатах исходных фотографий
@torch.no_grad()
def predict(model, rows, width=768, flip=False):
    model.eval()
    for i in range(0, len(rows), 6):
        group = rows[i:i+6]
        x = tensor([cv.resize(r[1], (width, width*3//4)) for r in group])
        p = model(x).sigmoid()
        if flip:
            p = (p + model(x.flip(3)).sigmoid().flip(2)) / 2
        for row, v in zip(group, p.cpu().numpy()):
            yield row, cv.resize(v, row[2].shape[::-1])


# подбирает порог по общему Dice валидационной части
def validate(model, rows, width=768, flip=False):
    hist = np.zeros((2, 101), np.int64)
    for (_, _, y, _, _), p in predict(model, rows, width, flip):
        ix = (p * 100).astype(np.int32) + 101 * y
        hist += np.bincount(ix.ravel(), minlength=202).reshape(2, 101)
    a = hist[:, ::-1].cumsum(1)[:, ::-1]
    ds = 2 * a[1] / (a[1, 0] + a.sum(0))
    th = int(ds[1:100].argmax()) + 1
    return dict(th=th, dice=float(ds[th]), width=width, flip=flip)


# обучает модель на реальных масках и сохраняет лучшую эпоху
def train(data, initial, out):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    train_rows, val = load(data / 'train'), load(data / 'val')
    pos = [r for r in train_rows if len(r[3])]
    neg = [r for r in train_rows if len(r[4]) and not len(r[3])]
    assert (len(train_rows), len(val), len(pos), len(neg)) == (568, 123, 195, 226)
    print(device, len(pos), len(neg), flush=True)
    model = UNet(initial).to(device)
    model.enc[0].requires_grad_(False)
    opt = torch.optim.AdamW([dict(params=model.enc.parameters(), lr=0.00006),
                             dict(params=model.up.parameters(), lr=0.001),
                             dict(params=model.head.parameters(), lr=0.001)])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.000005)
    history = []
    for epoch in range(1, 13):
        start = time.time()
        model.train()
        model.enc.eval()
        losses = []
        for step in range(32):
            batch = []
            for mode, group, n in [(0, pos, 5), (1, neg, 3), (2, train_rows, 2)]:
                for _ in range(n):
                    batch.append(window(group[rng.integers(len(group))], mode, rng))
            images, masks = zip(*batch)
            x = tensor(images) * float(rng.uniform(.85, 1.15)) + float(rng.uniform(-.15, .15))
            y = torch.from_numpy(np.stack(masks)).to(device).float()
            opt.zero_grad(set_to_none=True)
            z = model(x)
            p = z.sigmoid()
            bce = F.binary_cross_entropy_with_logits(z, y, reduction='none')
            loss = (bce * (1 + 15*y)).mean() + 1 - (2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        score = validate(model, val)
        score.update(epoch=epoch, loss=float(torch.stack(losses).mean()), seconds=time.time()-start)
        if not history or score['dice'] > max(r['dice'] for r in history):
            torch.save({'state': model.state_dict(), 'metrics': score}, out / 'unet.pt')
        history.append(score)
        (out / 'history.json').write_text(json.dumps(history, indent=2))
        print(score, flush=True)
    best = torch.load(out / 'unet.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(best['state'])
    configs = [validate(model, val, w, flip) for w in [512, 768] for flip in [False, True]]
    (out / 'validation.json').write_text(json.dumps(configs, indent=2))
    choice = max(configs, key=lambda r: r['dice'])
    (out / 'selected.json').write_text(json.dumps(choice, indent=2))
    print(choice, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=root.parents[1] / 'datasets/data')
    parser.add_argument('--initial', type=Path, default=root / 'H.pt')
    parser.add_argument('--out', type=Path, default=root / 'new_run')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    train(args.data, args.initial, args.out)
