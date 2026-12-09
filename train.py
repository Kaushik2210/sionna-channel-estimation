"""Train the neural channel estimator.

    python train.py              # full run (8k slots, 20 epochs; ~40 min on a 16-thread laptop CPU, minutes on a GPU)
    python train.py --quick      # smoke run (~1 min)

One network is trained over UE speeds 0-350 km/h and SNR -5..25 dB, so the
same weights are used at every test speed. The loss is each example's squared
error divided by the LS error on that example, which keeps high-SNR slots
from being drowned out by noisy ones and directly rewards beating LS.
"""
import argparse
import math
import time
from pathlib import Path

import torch
from sionna.phy import config

from nce.estimators import NeuralEstimator
from nce.system import Link, grid

SNR_RANGE = (-5.0, 25.0)
SPEED_RANGE_KMH = (0.0, 350.0)
ROOT = Path(__file__).parent


def make_dataset(link: Link, num: int, batch_size: int = 256):
    """Return LS grids, true grids and noise variances for num random slots."""
    h_ls, h, no = [], [], []
    for start in range(0, num, batch_size):
        n = min(batch_size, num - start)
        snr = torch.empty(n).uniform_(*SNR_RANGE)
        d = link.batch(n, snr)
        h_ls.append(grid(d["h_ls"]))
        h.append(grid(d["h"]))
        no.append(d["no"])
    return torch.cat(h_ls), torch.cat(h), torch.cat(no)


def relative_loss(h_hat, h, h_ls):
    err = (h_hat - h).abs().pow(2).mean(dim=(1, 2))
    ref = (h_ls - h).abs().pow(2).mean(dim=(1, 2))
    return (err / ref).mean()


@torch.no_grad()
def calibrate(model: NeuralEstimator, h_ls, h, no, bin_db: float = 2.0):
    """Store mean squared error per SNR bin, used as err_var by the receiver."""
    snr = -10 * torch.log10(no)
    pred = torch.cat([model(h_ls[i:i + 512], no[i:i + 512]) for i in range(0, len(no), 512)])
    mse = (pred - h).abs().pow(2).mean(dim=(1, 2)).cpu()
    snr = snr.cpu()
    edges = torch.arange(SNR_RANGE[0], SNR_RANGE[1] + bin_db, bin_db)
    centers, values = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (snr >= lo) & (snr < hi)
        if m.any():
            centers.append(float((lo + hi) / 2))
            values.append(float(mse[m].mean()))
    model.calib_snr_db = torch.tensor(centers, device=h.device)
    model.calib_mse = torch.tensor(values, device=h.device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=8192)
    p.add_argument("--val", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--channels", type=int, default=32)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default=str(ROOT / "results" / "neural_estimator.pt"))
    a = p.parse_args()
    if a.quick:
        a.train, a.val, a.epochs = 1024, 256, 3

    config.seed = 1
    torch.manual_seed(1)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    link = Link(*SPEED_RANGE_KMH)

    t0 = time.time()
    tr = make_dataset(link, a.train)
    va = make_dataset(link, a.val)
    print(f"generated {a.train}+{a.val} slots in {time.time() - t0:.0f}s", flush=True)

    model = NeuralEstimator(a.channels, a.blocks).to(config.device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    steps = a.epochs * math.ceil(a.train / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)

    for epoch in range(a.epochs):
        model.train()
        perm = torch.randperm(a.train)
        total = 0.0
        for i in range(0, a.train, a.batch):
            idx = perm[i:i + a.batch]
            h_ls, h, no = tr[0][idx], tr[1][idx], tr[2][idx]
            loss = relative_loss(model(h_ls, no), h, h_ls)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            v = relative_loss(model(va[0], va[2]), va[1], va[0])
        print(f"epoch {epoch + 1:2d}  train {10 * math.log10(total / a.train):6.2f} dB  "
              f"val {10 * math.log10(float(v)):6.2f} dB vs LS  ({time.time() - t0:.0f}s)", flush=True)

    calibrate(model, *va)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
