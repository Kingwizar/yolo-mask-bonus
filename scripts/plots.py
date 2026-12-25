"""Figures of the report:  python scripts/plots.py [balance] [curves] [overfit] [conf]"""
import sys
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import FIG, NAMES, WORK, images, read_boxes
from errors import match

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
C = ["#257de0", "#f47230", "#00b894"]                    # blue, orange, aqua: fixed order
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "lines.linewidth": 1.6,
                     "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 170, "axes.titlesize": 9.5})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png"); plt.close(fig); print(f"results/figures/{name}.png")


def results(run):
    d = pd.read_csv(WORK / f"runs/train/{run}/results.csv"); d.columns = [c.strip() for c in d.columns]
    return d


def balance():
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    splits = ["train", "val", "test"]
    for k, name in enumerate(["none (half-worn)", "bad (no mask)", "good (mask)"]):
        n = [Counter(int(b[0]) for f in images(s) for b in read_boxes(f.with_suffix(".txt")))[k] for s in splits]
        x = np.arange(3) + (k-1)*.27
        ax.bar(x, n, .25, color=C[k], label=name)
        for a, b in zip(x, n):
            ax.text(a, b + 25, str(b), ha="center", fontsize=8)
    ax.set_xticks(range(3), [f"{s}\n({len(images(s))} images)" for s in splits]); ax.grid(axis="x", visible=False)
    ax.set_ylabel("labelled faces"); ax.legend(loc="upper right")
    save(fig, "class_balance")


def curves():
    """Task C: one column per setting, loss on top and mAP below; the baseline is always blue."""
    groups = [("Model size", [("baseline", "v5s (baseline)"), ("size_n", "v5n"), ("size_m", "v5m")]),
              ("Image size", [("baseline", "640 (baseline)"), ("img416", "416"), ("img832", "832")]),
              ("Pretraining", [("baseline", "yolov5s.pt (baseline)"), ("scratch", "from scratch")]),
              ("Training data", [("baseline", "100% (baseline)"), ("data50", "50%"), ("data25", "25%")])]
    fig, ax = plt.subplots(2, 4, figsize=(11, 4.6), sharey="row", sharex=True)
    for j, (title, runs) in enumerate(groups):
        for (r, lab), c in zip(runs, C):
            d = results(r); e = d["epoch"] + 1
            ax[0, j].plot(e, d[["val/box_loss", "val/obj_loss", "val/cls_loss"]].sum(axis=1), color=c, label=lab)
            ax[1, j].plot(e, d["metrics/mAP_0.5"], color=c, label=lab)
        ax[0, j].set_title(title); ax[0, j].legend(); ax[1, j].set_xlabel("epoch")
    ax[0, 0].set_ylabel("val loss (box+obj+cls)"); ax[1, 0].set_ylabel("val mAP@0.5")
    save(fig, "ablation_curves")


def overfit(run="epochs100"):
    d = results(run); e = d["epoch"] + 1
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.5))
    for a, k in zip(ax, ("box", "obj", "cls")):
        a.plot(e, d[f"train/{k}_loss"], color=C[0], label="train"); a.plot(e, d[f"val/{k}_loss"], color=C[1], label="val")
        i = d[f"val/{k}_loss"].idxmin(); a.plot(e[i], d[f"val/{k}_loss"][i], "o", color=C[1], ms=5)
        a.set_title(f"{k} loss (dot = lowest val, epoch {e[i]})"); a.set_xlabel("epoch"); a.legend(); a.set_ylim(0)
    ax[3].plot(e, d["metrics/mAP_0.5"], color=C[0], label="mAP@0.5"); ax[3].plot(e, d["metrics/mAP_0.5:0.95"], color=C[1], label="mAP@0.5:0.95")
    ax[3].set_title("val mAP"); ax[3].set_xlabel("epoch"); ax[3].set_ylim(0, 1); ax[3].legend()
    save(fig, "overfitting")


def pr_at(run, conf, split="test"):
    """Precision and recall per class at one confidence threshold (IoU 0.5)."""
    tp, n, m = np.zeros(3), np.zeros(3), np.zeros(3)
    for f in images(split):
        gt, pr = read_boxes(f.with_suffix(".txt")), read_boxes(WORK / f"runs/test/{run}/labels/{f.stem}.txt", conf)
        for k in range(3):
            g, p = gt[gt[:, 0] == k], pr[pr[:, 0] == k]
            tp[k] += len(match(g, p)); n[k] += len(g); m[k] += len(p)
    return tp / np.maximum(m, 1), tp / n, tp, m, n


def conf(run="baseline"):
    """Task B: what changing --conf does to precision and recall."""
    T = [.05, .1, .15, .2, .25, .3, .4, .5, .6, .7]
    R = [pr_at(run, t) for t in T]
    fig, ax = plt.subplots(1, 3, figsize=(8.6, 2.5), sharey=True)
    for k, a in enumerate(ax):
        a.plot(T, [r[0][k] for r in R], color=C[0], label="precision"); a.plot(T, [r[1][k] for r in R], color=C[1], label="recall")
        a.set_title(NAMES[k]); a.set_xlabel("--conf"); a.set_ylim(0, 1)
    ax[0].legend()
    save(fig, f"conf_tradeoff")
    for t, r in zip(T, R):
        print(f"conf {t:.2f}  " + "  ".join(f"{NAMES[k]}: P={r[0][k]:.2f} R={r[1][k]:.2f} ({int(r[2][k])}/{int(r[4][k])})" for k in range(3)))


if __name__ == "__main__":
    for f in sys.argv[1:] or ["balance", "curves", "overfit", "conf"]:
        globals()[f]()
