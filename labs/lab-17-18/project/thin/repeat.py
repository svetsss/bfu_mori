import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import thin


# формирует пары с линией и без неё на фиксированных фонах
def sample(backgrounds):
    rng = np.random.default_rng(313)
    pairs = [thin.synth(bg, rng, flag) for bg in backgrounds for flag in (True, False)]
    return np.stack([thin.features(a) for a, _ in pairs]), np.stack([b for _, b in pairs])


# вычисляет взвешенную кросс-энтропию и потерю по мягкому Dice
def criterion(z, t):
    p = z.sigmoid()
    bce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
    return (bce * (1 + 12 * t)).mean() + 1 - (2 * (t * p).sum() + 1) / (p.sum() + t.sum() + 1)


# измеряет качество без обновления параметров
@torch.no_grad()
def evaluate(model, data):
    x, y = data
    logits = torch.cat([model(thin.inputs(x[i:i+12])).cpu() for i in range(0, len(y), 12)])
    loss = criterion(logits, torch.from_numpy(y).float()).item()
    hist = thin.histograms(logits.sigmoid().numpy(), y)
    return loss, thin.measure(hist, 90)["dice"], thin.measure(hist)


# повторяет исходное обучение и продолжает его с постоянным шагом
def run(seed, output, train, probe, val):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = thin.UNet().to(thin.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.00012)
    history = []
    for epoch in range(1, 25):
        model.train()
        lr = opt.param_groups[0]["lr"]
        losses = []
        for _ in range(40):
            pairs = []
            for j in range(12):
                bg = train[rng.integers(len(train))]
                bg = np.rot90(bg, int(rng.integers(4)))
                if rng.random() < 0.5:
                    bg = bg[:, ::-1]
                pairs.append(thin.synth(bg, rng, j < 9))
            x = thin.inputs(np.stack([thin.features(a) for a, _ in pairs]))
            t = torch.from_numpy(np.stack([b for _, b in pairs])).float().to(thin.device)
            loss = criterion(model(x), t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        if epoch <= 12:
            sched.step()
        model.eval()
        probe_loss, probe90, _ = evaluate(model, probe)
        val_loss, val90, metrics = evaluate(model, val)
        row = dict(seed=seed, epoch=epoch, lr=lr, loss=torch.stack(losses).mean().item(),
                   probe_loss=probe_loss, probe90=probe90, val_loss=val_loss, val90=val90, **metrics)
        print(seed, epoch, round(row["loss"], 4), round(val_loss, 4), round(val90, 4), round(row["dice"], 4), flush=True)
        history.append(row)
        (output / f"seed_{seed}.json").write_text(json.dumps(history, indent=2))
        checkpoint = {"state": model.state_dict(), "metrics": row}
        if epoch in (12, 24):
            torch.save(checkpoint, output / f"{seed}_epoch_{epoch}.pt")
        if row["dice"] == max(r["dice"] for r in history):
            torch.save(checkpoint, output / f"{seed}_best.pt")


# проверяет фоны и запускает три серии
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    train, valid = thin.bgdata("train"), thin.bgdata("val")
    assert len(train) == 347 and len(valid) == 89
    indices = np.random.default_rng(313).choice(len(train), len(valid), replace=False)
    probe = sample([train[i] for i in indices])
    val = sample(valid)
    print(thin.device, hashlib.sha256(val[1].tobytes()).hexdigest(), flush=True)
    for seed in (42, 43, 44):
        run(seed, out, train, probe, val)


if __name__ == "__main__":
    main()
