"""Compare LS, LMMSE, neural and perfect CSI. Writes figures and results/results.md.

    python evaluate.py           # full run (~1 h on a laptop CPU)
    python evaluate.py --quick   # small run to check everything works

Every estimator sees exactly the same received slots at each point, so the
differences between curves come from the estimators, not from random draws.
"""
import argparse
import time
from pathlib import Path

import matplotlib
import torch
from sionna.phy import config
from sionna.phy.nr import PUSCHReceiver
from sionna.phy.utils import compute_bler

from nce.estimators import NeuralChannelEstimator, lmmse_estimator, load_model
from nce.system import Link, doppler_hz, grid, nmse_db

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
# Okabe-Ito, colour-blind safe
COLORS = {"LS": "#E69F00", "LMMSE": "#0072B2", "Neural": "#009E73", "Perfect CSI": "#000000"}
MARKERS = {"LS": "o", "LMMSE": "s", "Neural": "^", "Perfect CSI": ""}


def estimators_for(link: Link, model, cov_samples: int):
    return {"LS": link.ls, "LMMSE": lmmse_estimator(link, cov_samples),
            "Neural": NeuralChannelEstimator(model, link)}


def batches(link, total, snr_db, size=256):
    for start in range(0, total, size):
        yield link.batch(min(size, total - start), snr_db)


def nmse_vs_snr(link, ests, snrs, n):
    out = {k: [] for k in ests}
    for snr in snrs:
        acc = {k: [] for k in ests}
        h_all = []
        for d in batches(link, n, snr):
            h_all.append(grid(d["h"]))
            for k, e in ests.items():
                acc[k].append(grid(e(d["y"], d["no"])[0]))
        h = torch.cat(h_all)
        for k in ests:
            out[k].append(nmse_db(torch.cat(acc[k]), h))
    return out


def bler_vs_snr(link, ests, snrs, n):
    rxs = {k: PUSCHReceiver(link.tx, channel_estimator=e) for k, e in ests.items()}
    rxs["Perfect CSI"] = PUSCHReceiver(link.tx, channel_estimator="perfect")
    out = {k: [] for k in rxs}
    for snr in snrs:
        err = {k: 0.0 for k in rxs}
        for d in batches(link, n, snr):
            for k, rx in rxs.items():
                args = (d["y"], d["no"], d["h"]) if k == "Perfect CSI" else (d["y"], d["no"])
                b_hat = rx(*args)
                err[k] += float(compute_bler(d["b"], b_hat)) * d["b"].shape[0]
        for k in rxs:
            out[k].append(err[k] / n)
    return out


def plot_curves(curves_by_speed, snrs, ylabel, path, log=False):
    fig, axes = plt.subplots(1, len(curves_by_speed), figsize=(5.2 * len(curves_by_speed), 4),
                             sharey=True)
    for ax, (speed, curves) in zip(axes, curves_by_speed.items()):
        for k, ys in curves.items():
            ys_plot = [max(y, 1e-4) for y in ys] if log else ys
            ax.plot(snrs, ys_plot, marker=MARKERS[k], color=COLORS[k], label=k,
                    linestyle="--" if k == "Perfect CSI" else "-")
        ax.set_title(f"{speed} km/h  (Doppler {doppler_hz(speed):.0f} Hz)")
        ax.set_xlabel("SNR per resource element [dB]")
        ax.grid(True, which="both", alpha=0.3)
        if log:
            ax.set_yscale("log")
    axes[0].set_ylabel(ylabel)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def nmse_vs_speed(model, speeds, snr_db, n, cov_samples):
    out = {k: [] for k in ("LS", "LMMSE", "Neural")}
    for v in speeds:
        link = Link(v)
        r = nmse_vs_snr(link, estimators_for(link, model, cov_samples), [snr_db], n)
        for k in out:
            out[k].append(r[k][0])
        print(f"  speed {v} km/h: " + ", ".join(f"{k} {r[k][0]:.2f}" for k in out), flush=True)
    return out


def plot_grid_example(model, path, speed=300, snr_db=10.0):
    link = Link(speed)
    ests = estimators_for(link, model, 2048)
    d = link.batch(1, snr_db)
    h = grid(d["h"])[0]
    panels = [("|h| (true channel)", h.abs(), "viridis")]
    for k, e in ests.items():
        err = (grid(e(d["y"], d["no"])[0])[0] - h).abs()
        panels.append((f"{k} error |h_hat - h|", err, "magma"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 1.6 * len(panels)), sharex=True)
    vmax = max(float(p[1].max()) for p in panels[1:])
    for ax, (title, img, cmap) in zip(axes, panels):
        im = ax.imshow(img.cpu().numpy(), aspect="auto", origin="lower", cmap=cmap,
                       vmin=0, vmax=None if cmap == "viridis" else vmax)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("symbol")
        fig.colorbar(im, ax=ax, pad=0.01)
    axes[-1].set_xlabel("subcarrier")
    fig.suptitle(f"One slot at {speed} km/h, SNR {snr_db:.0f} dB (DMRS on symbols 2 and 11)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def table(title, xs, xlabel, curves, fmt):
    lines = [f"### {title}", "", "| " + xlabel + " | " + " | ".join(curves) + " |",
             "|" + "---|" * (len(curves) + 1)]
    for i, x in enumerate(xs):
        lines.append(f"| {x} | " + " | ".join(fmt(curves[k][i]) for k in curves) + " |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--tag", default="", help="suffix for output files, e.g. _big")
    p.add_argument("--model", default=str(RESULTS / "neural_estimator.pt"))
    a = p.parse_args()
    config.seed = 7
    torch.manual_seed(7)
    model = load_model(a.model).to(config.device)

    speeds = (3, 300)
    nmse_snrs = [-5, 0, 5, 10, 15, 20, 25]
    bler_snrs = [4, 6, 8, 10, 12, 14, 16]
    n_nmse, n_bler, cov = (512, 512, 2048) if not a.quick else (64, 64, 256)
    speed_sweep = [0, 50, 100, 200, 300, 400, 500]
    if a.quick:
        nmse_snrs, bler_snrs, speed_sweep = [0, 20], [8, 14], [0, 500]

    t0 = time.time()
    nmse, bler = {}, {}
    for v in speeds:
        link = Link(v)
        ests = estimators_for(link, model, cov)
        nmse[v] = nmse_vs_snr(link, ests, nmse_snrs, n_nmse)
        print(f"NMSE {v} km/h done ({time.time() - t0:.0f}s)", flush=True)
        bler[v] = bler_vs_snr(link, ests, bler_snrs, n_bler)
        print(f"BLER {v} km/h done ({time.time() - t0:.0f}s)", flush=True)
    print("NMSE vs speed at 10 dB", flush=True)
    sweep = nmse_vs_speed(model, speed_sweep, 10.0, n_nmse, cov)

    suffix = "_quick" if a.quick else a.tag
    RESULTS.mkdir(exist_ok=True)
    plot_curves(nmse, nmse_snrs, "channel estimate NMSE [dB]", RESULTS / f"nmse{suffix}.png")
    plot_curves(bler, bler_snrs, "block error rate (LDPC)", RESULTS / f"bler{suffix}.png", log=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, ys in sweep.items():
        ax.plot(speed_sweep, ys, marker=MARKERS[k], color=COLORS[k], label=k)
    ax.axvspan(350, max(speed_sweep), color="0.9", label="outside training range")
    ax.set_xlabel("UE speed [km/h]")
    ax.set_ylabel("NMSE at 10 dB SNR [dB]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / f"nmse_vs_speed{suffix}.png", dpi=130)
    plt.close(fig)
    plot_grid_example(model, RESULTS / f"grid_example{suffix}.png")

    md = ["# Results", "",
          f"Samples per point: {n_nmse} slots (NMSE), {n_bler} transport blocks (BLER). "
          "Same slots for every estimator at each point.", ""]
    for v in speeds:
        md.append(table(f"NMSE [dB], {v} km/h", nmse_snrs, "SNR dB", nmse[v], lambda x: f"{x:.2f}"))
        md.append(table(f"BLER, {v} km/h", bler_snrs, "SNR dB", bler[v], lambda x: f"{x:.3f}"))
    md.append(table("NMSE [dB] at 10 dB SNR vs speed (trained on 0-350 km/h)", speed_sweep,
                    "km/h", sweep, lambda x: f"{x:.2f}"))
    (RESULTS / f"results{suffix}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
