"""Дополнительная сегментация тонких линий. Обучение и проверка U-Net."""

import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from torch import nn

base = Path(__file__).resolve().parent
device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


cv.setNumThreads(1)
N = 224


# Задаём центр, касательную, изгиб и меняющуюся вдоль линии непрозрачность.
def synth(bg, rng, positive=True):
    a = bg.astype(np.float32)
    target = np.zeros((N, N), np.uint8)
    if positive:
        for i in range(1 + int(rng.random() < 0.17)):
            theta = rng.uniform(0, np.pi)
            v = np.array([np.cos(theta), np.sin(theta)])
            u = np.array([-v[1], v[0]])
            c = rng.uniform(35, 189, 2)
            length = rng.uniform(40, 320)
            t = np.linspace(-0.5, 0.5, 90)
            bend = rng.uniform(-0.45, 0.45) * length * t * t
            wiggle = np.interp(t, np.linspace(-0.5, 0.5, 12), rng.normal(0, 0.35, 12))
            pts = c + length * t[:, None] * v + (bend + wiggle)[:, None] * u
            width = rng.choice([1, 1, 1, 1, 2, 2, 3])
            layer = np.zeros_like(target)
            cv.polylines(
                layer,
                [np.rint(pts * 16).astype("int32")],
                False,
                255,
                int(width),
                cv.LINE_AA,
                4,
            )
            strength = rng.uniform(0.09, 0.85)
            shade = 255 if rng.random() < 0.72 else 0
            alpha = (
                cv.GaussianBlur(layer, (5, 5), rng.uniform(0.3, 1.05)).astype(
                    np.float32
                )
                / 255
            )
            fade = cv.resize(rng.uniform(0.45, 1.1, (4, 4)).astype("float32"), (N, N))
            a += ((alpha * fade * strength)[:, :, None]) * (shade - a)
            target[layer > 72] = 1
    a += rng.normal(0, rng.uniform(0, 2.2), (N, N, 1))
    a = np.clip(a, 0, 255).astype("uint8")
    if rng.random() < 0.6:
        a = cv.imdecode(
            cv.imencode(
                ".jpg", a, [cv.IMWRITE_JPEG_QUALITY, int(rng.integers(68, 98))]
            )[1],
            cv.IMREAD_COLOR,
        )
    return a, target


kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))


# Четыре канала описывают яркость, локальный контраст и светлые либо тёмные линии.
def features(rgb):
    g = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    white = cv.morphologyEx(g, cv.MORPH_TOPHAT, kernel)
    black = cv.morphologyEx(g, cv.MORPH_BLACKHAT, kernel)
    diff = g.astype("float32") - cv.GaussianBlur(g, (0, 0), 2)
    return np.stack(
        [
            (g.astype("float32") - 128) / 100,
            np.clip(diff / 24, -3, 3),
            np.minimum(white / 32, 3),
            np.minimum(black / 32, 3),
        ],
        -1,
    ).astype("float32")


def filt(rgb):
    f = features(rgb)
    x = np.maximum(f[:, :, 2], f[:, :, 3])
    return np.minimum(1, cv.GaussianBlur(x, (3, 3), 0.65) * 0.45)


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
    )


# Пропуски между уровнями кодировщика и декодировщика сохраняют мелкие детали.
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.ModuleList([block(4, 8), block(8, 16), block(16, 32)])
        self.center = block(32, 64)
        self.up = nn.ModuleList([block(96, 32), block(48, 16), block(24, 8)])
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        residuals = []
        for layer in self.down:
            x = layer(x)
            residuals.append(x)
            x = F.max_pool2d(x, 2)
        x = self.center(x)
        for layer, skip in zip(self.up, reversed(residuals)):
            x = layer(
                torch.cat((skip, F.interpolate(x, scale_factor=2, mode="nearest")), 1)
            )
        return self.head(x)[:, 0]


# Входные массивы хранят каналы в конце, свёрточные слои ожидают их на второй оси.
def inputs(a):
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().to(device)


@torch.no_grad()
def pred(model, x):
    return model(inputs(x)).sigmoid().cpu().numpy()


def bgdata(split):
    paths = sorted((base / "bg" / split).glob("*.png"))
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    assert all(im.shape == (N, N, 3) for im in imgs)
    return imgs


# Проверочные пары фиксированы. Обучающие примеры создаются заново на каждом шаге.
def train(output):
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    tr = bgdata("train")
    val = bgdata("val")
    print(len(tr), len(val))
    if len(tr) != 347 or len(val) != 89:
        raise ValueError("Сначала восстановите фоны командой backgrounds.py")
    vr = np.random.default_rng(313)
    tests = [synth(bg, vr, positive) for bg in val for positive in (True, False)]
    vx = np.stack([features(a) for a, b in tests])
    vy = np.stack([b for a, b in tests])

    def metric(p):
        return measure(histograms(p, vy))

    print("filter", metric([filt(a) for a, b in tests]))
    model = UNet().to(device)
    print(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.00012)
    logs = []
    best = -1
    for ep in range(12):
        start = time.time()
        model.train()
        losses = []
        for it in range(40):
            pairs = []
            for j in range(12):
                bg = tr[rng.integers(len(tr))]
                bg = np.rot90(bg, int(rng.integers(4)))
                if rng.random() < 0.5:
                    bg = bg[:, ::-1]
                pairs.append(synth(bg, rng, j < 9))
            if it == 0 and ep == 0:
                grid = np.vstack(
                    [
                        np.hstack([a for a, b in pairs[i : i + 4]])
                        for i in range(0, 12, 4)
                    ]
                )
                Image.fromarray(grid).save(output / "synthetic.png")
            x = inputs(np.stack([features(a) for a, b in pairs]))
            t = torch.from_numpy(np.stack([b for a, b in pairs])).float().to(device)
            z = model(x)
            p = z.sigmoid()
            # Ошибка пропуска пикселя штриха имеет вес 13. Dice учитывает перекрытие.
            loss = (
                (
                    F.binary_cross_entropy_with_logits(z, t, reduction="none")
                    * (1 + 12 * t)
                ).mean()
                + 1
                - (2 * (t * p).sum() + 1) / (p.sum() + t.sum() + 1)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        sched.step()
        model.eval()
        v = metric(
            np.concatenate([pred(model, vx[i : i + 12]) for i in range(0, len(vx), 12)])
        )
        v.update(
            epoch=ep + 1,
            loss=float(torch.stack(losses).mean()),
            seconds=time.time() - start,
        )
        print(v)
        logs.append(v)
        (output / "training.json").write_text(json.dumps(logs, indent=2))
        # Эпоха и порог выбираются без доступа к тестовым изображениям.
        if v["dice"] > best:
            best = v["dice"]
            torch.save({"state": model.state_dict(), "metrics": v}, output / "thin.pt")


# Один порог для всей выборки. Из 99 значений выбирается максимум общего Dice.
def histograms(outputs, targets):
    out = []
    for p, m in zip(outputs, targets):
        q = np.asarray(
            Image.fromarray(p).resize(m.shape[::-1], Image.Resampling.BILINEAR)
        )
        q = (100 * np.clip(q, 0, 1)).astype(np.int32)
        out.append(np.bincount((q + 101 * m).ravel(), minlength=202).reshape(2, 101))
    return np.array(out)


def measure(hist, thr=None):
    a = hist.sum(0)[:, ::-1].cumsum(1)[:, ::-1]
    pred = a.sum(0)
    gt = a[1, 0]
    tp = a[1]
    ds = 2 * tp / (gt + pred)
    if thr is None:
        thr = int(ds[1:100].argmax() + 1)
    return {
        "th": thr,
        "dice": float(ds[thr]),
        "precision": float(tp[thr] / max(1, pred[thr])),
        "recall": float(tp[thr] / gt),
    }


# Весовая карта Ханна уменьшает вклад краёв перекрывающихся фрагментов.
def mosaic(arr, size, fn, bs=8):
    h, w = arr.shape[:2]
    pad = 16
    a = np.pad(
        arr,
        ((pad, max(pad, size - h - pad)), (pad, max(pad, size - w - pad)), (0, 0)),
        mode="reflect",
    )

    def axis(d):
        return np.linspace(
            0, d - size, int(np.ceil((d - size) / (size * 0.72))) + 1, dtype=int
        )

    coords = [(y, x) for y in axis(a.shape[0]) for x in axis(a.shape[1])]
    z = np.zeros(a.shape[:2], np.float32)
    wt = np.zeros_like(z)
    weight = np.maximum(0.035, np.outer(np.hanning(size), np.hanning(size))).astype(
        "float32"
    )
    for i in range(0, len(coords), bs):
        loc = coords[i : i + bs]
        batch = np.stack([a[y : y + size, x : x + size] for y, x in loc])
        for (y, x), p in zip(loc, fn(batch)):
            z[y : y + size, x : x + size] += weight * p
            wt[y : y + size, x : x + size] += weight
    assert wt.min() > 0
    return (z / wt)[pad : pad + h, pad : pad + w]


def clean(p):
    # Убираем слишком короткие и широкие компоненты по размеру и площади.
    n, labels, st, _ = cv.connectedComponentsWithStats(
        p.astype("uint8"), connectivity=8
    )
    span = np.maximum(st[:, 2], st[:, 3])
    keep = (span >= max(14, round(max(p.shape) * 0.012))) & (st[:, 4] < span * 10)
    keep[0] = False
    return keep[labels]


def load(weights):
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    net = UNet().to(device)
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck["metrics"]["th"]


def read_mask(path):
    return np.asarray(Image.open(path).convert("L")) > 0


def predict(net, th, im):
    probability = mosaic(features(np.asarray(im)), N, lambda a: pred(net, a), 12)
    return clean(probability * 100 >= th)


def evaluate(net, th, data, output, web_only):
    # Основная маска получена ансамблем Hc + S с отражением. Никакая разметка
    # не передаётся в U-Net. Оцениваем обе сети и логическое объединение.
    ids = [] if web_only else (data / "body.txt").read_text().split()
    if not web_only and (len(set(ids)) != 110 or len(ids) != 110):
        raise ValueError("Ожидается список из 110 уникальных кадров CarDD")
    web = json.loads((base / "web/lines.json").read_text())
    rows = []
    for group in ("old", "new") if web_only else ("card", "old", "new"):
        folder = output / group
        folder.mkdir(parents=True, exist_ok=True)
        for k in (
            ids
            if group == "card"
            else [k for k, r in web.items() if r["group"] == group]
        ):
            if group == "card":
                im = Image.open(data / "test" / f"{k}.jpg").convert("RGB")
                main = read_mask(data / "base" / f"{k}.png")
                y = read_mask(data / "test" / f"{k}_mask.png")
            else:
                im = Image.open(base / "web" / f"{k}.png").convert("RGB")
                main = read_mask(base / "web" / f"{k}_base.png")
                # На веб-фото размечена только выбранная линия, без полигонов.
                ref = Image.new("L", im.size)
                ImageDraw.Draw(ref).line(list(map(tuple, web[k]["line"])), fill=1)
                y = np.asarray(ref) > 0
            thin = predict(net, th, im)
            if main.shape != thin.shape or y.shape != thin.shape:
                raise ValueError(f"Несовпадение размеров для {k}")
            for method, p in [
                ("base", main),
                ("unet", thin),
                ("combined", main | thin),
            ]:
                if method != "base":
                    Image.fromarray(p.astype("uint8") * 255).save(
                        folder / f"{k}_{method}.png"
                    )
                r = {
                    "group": group,
                    "id": k,
                    "method": method,
                    "pixels": int(p.sum()),
                    "gt": int(y.sum()),
                    "tp": int((p & y).sum()),
                }
                if group != "card":
                    # Квадратный допуск в 1% длинной стороны, а не радиус круга.
                    tol = max(1, round(max(im.size) * 0.01))
                    dilated = cv.dilate(
                        p.astype("uint8"), np.ones((2 * tol + 1, 2 * tol + 1), "uint8")
                    )
                    r.update(
                        tol=tol,
                        coverage=float(dilated[y].mean()),
                        exact=float(p[y].mean()),
                    )
                rows.append(r)
        for name in ["base", "unet", "combined"]:
            subset = [r for r in rows if r["method"] == name and r["group"] == group]
            if group == "card":
                # Суммируем числа пикселей до деления, чтобы повторить протокол CarDD.
                dice = (
                    2
                    * sum(r["tp"] for r in subset)
                    / sum(r["pixels"] + r["gt"] for r in subset)
                )
                false = sum(r["gt"] == 0 and r["pixels"] >= 16 for r in subset)
                print(group, name, len(subset), f"Dice={dice:.6f}", f"FP16={false}")
            else:
                print(
                    group,
                    name,
                    len(subset),
                    *(
                        f"{field}={np.mean([r[field] for r in subset]):.2%}"
                        for field in ["coverage", "exact"]
                    ),
                )
    (output / "per_image.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["evaluate", "train", "predict"])
    parser.add_argument("--data", type=Path, default=base.parent / "data")
    parser.add_argument("--weights", type=Path, default=base / "thin.pt")
    parser.add_argument("--output", type=Path, default=Path("thin_results"))
    parser.add_argument("--image", type=Path)
    parser.add_argument("--web-only", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    global device
    if args.cpu:
        device = "cpu"
    if args.output.resolve() == base:
        parser.error("Для результатов выберите отдельную папку.")
    args.output.mkdir(parents=True, exist_ok=True)
    print("Устройство", device)
    if args.mode == "train":
        train(args.output)
        return
    net, th = load(args.weights)
    if args.mode == "evaluate":
        evaluate(net, th, args.data, args.output, args.web_only)
    else:
        if not args.image:
            parser.error("Для predict нужен параметр --image")
        im = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
        p = predict(net, th, im)
        Image.fromarray(p.astype("uint8") * 255).save(args.output / "thin_mask.png")


if __name__ == "__main__":
    main()
