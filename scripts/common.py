"""Helpers shared by the analysis scripts: read logs, labels and predictions."""
import re
from pathlib import Path
import numpy as np
from experiments import BASE, EXP, LOGS, REPO, WORK, is_v5   # noqa: F401

NAMES = ["none", "bad", "good"]
FIG = REPO / "results/figures"
NUM = r"([\d.]+(?:e-?\d+)?)"


def metrics(log):
    """Last P / R / mAP50 / mAP50-95 table printed in a YOLOv5 or Ultralytics log."""
    txt = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", Path(log).read_text(errors="replace"))
    out = {}
    for c in ["all"] + NAMES:
        m = re.findall(rf"^\s*{c}\s+(\d+)\s+(\d+)\s+{NUM}\s+{NUM}\s+{NUM}\s+{NUM}\s*$", txt.replace("\r", "\n"), re.M)
        if m:
            out[c] = dict(zip(("P", "R", "mAP50", "mAP50-95"), map(float, m[-1][2:])), n=int(m[-1][1]))
    return out


def speeds(run):
    m = re.findall(rf"^{run} +{NUM}ms pre-process, {NUM}ms inference, {NUM}ms post-process", (LOGS / "speed.log").read_text(), re.M)[-1]
    return tuple(float(x) for x in m)


def train_hours(log):
    return float(re.findall(r"epochs completed in ([\d.]+) hours", Path(log).read_text(errors="replace"))[-1])


def size(run):
    """(parameters in millions, GFLOPs at 640) of the fused model used at inference."""
    c = {**BASE, **EXP[run]}
    if is_v5(c):
        m = re.findall(r"summary[^\n]*?([\d,]+) parameters[^\n]*?([\d.]+) GFLOPs", (LOGS / f"test_{run}.log").read_text(errors="replace"))[-1]
        return int(m[0].replace(",", "")) / 1e6, float(m[1])
    from ultralytics import YOLO
    import thop, torch
    net = YOLO(WORK / f"runs/train/{c.get('use', run)}/weights/best.pt").model
    net.model[-1].end2end = "extra" in c                 # fuse() keeps only the head that is used
    net = net.fuse(verbose=False)
    macs = thop.profile(net, [torch.zeros(1, 3, 640, 640)], verbose=False)[0]
    return sum(p.numel() for p in net.parameters()) / 1e6, macs * 2 / 1e9


def images(split):
    return [Path(x) for x in (WORK / f"cfg_mask/{split}.txt").read_text().split()]


def read_boxes(f, conf=0.0):
    """[class, x1, y1, x2, y2, conf] in relative units; empty array if the file is missing."""
    f = Path(f)
    rows = [list(map(float, l.split())) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    rows = [[r[0], r[1]-r[3]/2, r[2]-r[4]/2, r[1]+r[3]/2, r[2]+r[4]/2, r[5] if len(r) > 5 else 1.0] for r in rows]
    a = np.array(rows).reshape(-1, 6)
    return a[a[:, 5] >= conf]


def iou(a, b):
    """IoU matrix between two [.., x1, y1, x2, y2, ..] arrays from read_boxes."""
    a, b = a[:, None, 1:5], b[None, :, 1:5]
    wh = (np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).clip(0)
    inter = wh.prod(-1)
    return inter / ((a[..., 2:]-a[..., :2]).prod(-1) + (b[..., 2:]-b[..., :2]).prod(-1) - inter + 1e-9)
