"""Обучение H, Hc и S на исходных разбиениях с фиксированным seed."""
import argparse
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from models import Net, Seg

WORK = HERE / "work"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def dataset(split, size):
    """Маски обучения уменьшаем, валидацию оцениваем в разрешении подготовленного фото."""
    files = sorted((WORK / "data" / split).glob("*.jpg"))
    assert len(files) == {"train": 2816, "val": 810}[split]
    photos, labels = [], []
    selected = set((HERE / (split + ".txt")).read_text().split())
    subset = []
    for i, f in enumerate(files):
        if f.stem in selected:
            subset.append(i)
        photo = Image.open(f).convert("RGB")
        mask = Image.open(f.with_name(f.stem + "_mask.png"))
        assert photo.size == mask.size and mask.getextrema()[1] <= 1
        photos.append(np.asarray(photo.resize((size, size), Image.Resampling.BILINEAR)))
        if split == "train":
            mask = mask.resize((size, size), Image.Resampling.NEAREST)
        labels.append(np.asarray(mask))
    assert len(subset) == len(selected)
    return np.stack(photos), np.stack(labels) if split == "train" else labels, subset


def tensor(x):
    a = torch.from_numpy(x).to(DEVICE).permute(0, 3, 1, 2).contiguous().float()
    mean = torch.tensor([123.675, 116.28, 103.53], device=DEVICE)
    std = torch.tensor([58.395, 57.12, 57.375], device=DEVICE)
    return (a - mean[None, :, None, None]) / std[None, :, None, None]


@torch.no_grad()
def histogram(net, x, y, batch, flip=False):
    """Гистограммы позволяют проверить 99 порогов за один проход по изображениям."""
    net.eval()
    out = []
    for start in range(0, len(x), batch):
        a = tensor(x[start:start+batch])
        p = net(a).sigmoid()
        if flip:
            p = (p + net(a.flip(3)).sigmoid().flip(2)) * .5
        for prob, mask in zip(p.cpu().numpy(), y[start:start+batch]):
            q = np.asarray(Image.fromarray(prob).resize(mask.shape[::-1], Image.Resampling.BILINEAR))
            index = (100 * np.clip(q, 0, 1)).astype(np.int32) + 101 * mask
            out.append(np.bincount(index.ravel(), minlength=202).reshape(2, 101))
    return np.stack(out)


def measure(hist, threshold=None):
    counts = hist.sum(0)[:, ::-1].cumsum(1)[:, ::-1]
    pred, gt, tp = counts.sum(0), counts[1, 0], counts[1]
    dice = 2 * tp / (gt + pred)
    if threshold is None:
        threshold = int(dice[1:100].argmax() + 1)
    return dict(th=threshold, dice=float(dice[threshold]))


def init_model(tag):
    if tag == "S":
        return Seg(HERE / "pytorch_model.bin")
    # H стартует с весов этапа 2. Для Hc восстанавливаем лучшую эпоху H.
    model = Net()
    path = HERE / "G.pt" if tag == "H" else WORK / "H.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    model.enc[0].requires_grad_(False)
    return model


def fit(tag, batch):
    random.seed(42)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    size, epochs = {"H": (352, 5), "Hc": (352, 2), "S": (256, 4)}[tag]
    x, y, focused = dataset("train", size)
    vx, vy, selected = dataset("val", size)
    chosen = np.asarray(focused) if tag == "Hc" else np.arange(len(x))
    model = init_model(tag).to(DEVICE)
    # Энкодер меняется медленнее декодера. На втором этапе Hc обе скорости ниже.
    enc = list(model.enc.parameters())
    ids = set(map(id, enc))
    head = [p for p in model.parameters() if id(p) not in ids]
    lr, enc_lr = {"H": (.0004, .00008), "Hc": (.0001, .00002), "S": (.0008, .00006)}[tag]
    opt = torch.optim.AdamW([dict(params=head, lr=lr), dict(params=enc, lr=enc_lr)],
                            weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=3e-6)
    best, seconds, log = -1, 0., []
    for epoch in range(epochs):
        model.train()
        if tag != "S":
            model.enc.eval()  # Фиксируем статистику BatchNorm, не отключая градиенты.
        order = rng.permutation(chosen)
        losses = []
        start = time.perf_counter()
        for i in range(0, len(order), batch):
            ix = order[i:i+batch]
            if len(ix) == 1:
                ix = np.append(ix, order[0])
            imgs, masks = x[ix], y[ix]
            # Отражение применяем к фото и маске совместно, яркость меняем только у фото.
            flip = rng.random(len(ix)) < .5
            imgs[flip] = imgs[flip, :, ::-1]
            masks[flip] = masks[flip, :, ::-1]
            t = torch.from_numpy(masks).to(DEVICE).float()
            a = tensor(imgs) * float(rng.uniform(.9, 1.1)) + float(rng.uniform(-.12, .12))
            opt.zero_grad(set_to_none=True)
            z = model(a)
            p = z.sigmoid()
            # Вес положительного пикселя 3. Слагаемое Dice вычисляется по всему пакету.
            bce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
            loss = (bce * (1 + 2*t)).mean() + 1 - (2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        train_loss = float(torch.stack(losses).mean())
        assert np.isfinite(train_loss)
        seconds += time.perf_counter() - start
        schedule.step()
        hist = histogram(model, vx, vy, batch)
        stats = measure(hist[selected])
        stats.update(epoch=epoch+1, loss=train_loss, size=size, sec=seconds,
                     all_val=measure(hist, stats["th"])["dice"])
        print(tag, stats, flush=True)
        log.append(stats)
        (WORK / (tag + ".json")).write_text(json.dumps(log, indent=2))
        if stats["dice"] > best:
            best = stats["dice"]
            torch.save(dict(state=model.state_dict(), metrics=stats), WORK / (tag + ".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=["H", "Hc", "S"])
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.batch < 2:
        parser.error("Нужны минимум два кадра в пакете")
    fit(args.tag, args.batch)
