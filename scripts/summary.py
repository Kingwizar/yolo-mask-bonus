"""Tables of the report, rebuilt from the logs:  python scripts/summary.py [taskA|fix|clean|ablation|versions|seeds]"""
import sys
import numpy as np
from common import LOGS, NAMES, metrics, size, speeds, train_hours


def row(cells, w):
    print("| " + " | ".join(str(c).ljust(n) for c, n in zip(cells, w)) + " |")


def table(head, rows):
    w = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    row(head, w); print("|" + "|".join("-"*(n+2) for n in w) + "|")
    for r in rows:
        row(r, w)


def T(run):
    return metrics(LOGS / f"test_{run}.log")


def V(run):
    return metrics(LOGS / f"train_{run}.log")           # best.pt on the val set, printed at the end of training


def taskA():
    rows = []
    for lab, m in (("Lab split, YOLOv5m, scratch", V("lab_v5m_scratch")), ("Lab split, YOLOv5m", V("lab_v5m")), ("Lab split, YOLOv5s", V("lab_v5s")),
                   ("Baseline, val", V("baseline")), ("Baseline, TEST", T("baseline"))):
        for c in ["all"] + NAMES:
            r = m[c]; rows.append((lab, c, r["n"], *(f"{r[k]:.3f}" for k in ("P", "R", "mAP50", "mAP50-95"))))
    table(("run", "class", "faces", "P", "R", "mAP@0.5", "mAP@0.5:0.95"), rows)


def fix():
    rows = []
    for c in ["all"] + NAMES:
        a, b = T("baseline")[c], T("oversample")[c]
        rows.append((c, *(f"{a[k]:.3f} -> {b[k]:.3f}" for k in ("P", "R", "mAP50", "mAP50-95"))))
    table(("class", "P", "R", "mAP@0.5", "mAP@0.5:0.95"), rows)
    print(f"training time: {train_hours(LOGS/'train_baseline.log')*60:.1f} -> {train_hours(LOGS/'train_oversample.log')*60:.1f} min")


def clean():
    rows = []
    for r, lab in (("baseline", "YOLOv5s baseline"), ("epochs100", "YOLOv5s, 100 epochs"), ("oversample", "YOLOv5s oversampled"), ("cls10", "YOLOv5s, class loss x10"),
                   ("yolov8s", "YOLOv8s"), ("yolov8s_sgd", "YOLOv8s, SGD like YOLOv5"), ("yolo11s", "YOLO11s"), ("yolo26s", "YOLO26s")):
        a, b = T(r), metrics(LOGS / f"test_{r}_clean.log")
        rows.append((lab, *(f"{a[c]['mAP50']:.3f} -> {b[c]['mAP50']:.3f}" for c in ["all"] + NAMES), f"{a['all']['mAP50-95']:.3f} -> {b['all']['mAP50-95']:.3f}"))
    table(("run", "mAP@0.5 (100 -> 88 images)", *(f"AP50 {c}" for c in NAMES), "mAP@0.5:0.95"), rows)


def ablation():
    names = [("baseline", "baseline: v5s, 640, 30 ep, pretrained"), ("size_n", "model = YOLOv5n"), ("size_m", "model = YOLOv5m"),
             ("img416", "img = 416"), ("img832", "img = 832"), ("scratch", "from scratch"), ("epochs100", "epochs = 100"),
             ("data50", "50% of train"), ("data25", "25% of train")]
    rows = []
    for r, lab in names:
        m, s = T(r), speeds(r)
        rows.append((lab, f"{m['all']['mAP50']:.3f}", f"{m['all']['mAP50-95']:.3f}", *(f"{m[c]['mAP50']:.2f}" for c in NAMES),
                     f"{train_hours(LOGS/f'train_{r}.log')*60:.1f}", f"{s[1]:.1f}", f"{sum(s):.1f}"))
    table(("setting", "test mAP@0.5", "test mAP@0.5:0.95", *NAMES, "train (min)", "inference (ms)", "pre+inf+NMS (ms)"), rows)


def versions():
    rows = []
    for r, lab in (("baseline", "YOLOv5s"), ("yolov8s", "YOLOv8s"), ("yolo11s", "YOLO11s"), ("yolo26s", "YOLO26s (NMS head)"),
                   ("yolo26s_e2e", "YOLO26s (NMS-free)")):
        m, s, z = T(r), speeds(r), size(r)
        rows.append((lab, f"{z[0]:.2f}", f"{z[1]:.1f}", *(f"{m[c]['mAP50']:.3f}" for c in NAMES), f"{m['all']['mAP50']:.3f}",
                     f"{m['all']['mAP50-95']:.3f}", " / ".join(f"{x:.1f}" for x in s)))
    table(("model", "params (M)", "GFLOPs", "AP50 none", "AP50 bad", "AP50 good", "mAP@0.5", "mAP@0.5:0.95", "pre / infer / post (ms)"), rows)


def seeds():
    rows = []
    for lab, g in (("baseline", ("baseline", "baseline_s1", "baseline_s2")), ("oversample", ("oversample", "oversample_s1", "oversample_s2"))):
        for c in ["all"] + NAMES:
            a = np.array([[T(r)[c]["mAP50"], T(r)[c]["mAP50-95"]] for r in g])
            rows.append((lab, c, "  ".join(f"{x:.3f}" for x in a[:, 0]), *(f"{a[:, i].mean():.3f} ± {a[:, i].std(ddof=1):.3f}" for i in (0, 1))))
    table(("run", "class", "mAP@0.5 (seed 0, 1, 2)", "mAP@0.5 mean ± sd", "mAP@0.5:0.95 mean ± sd"), rows)


if __name__ == "__main__":
    for f in sys.argv[1:]:
        globals()[f]()
