"""Task B: list every test error of a run (conf >= 0.25) and crop each one.

A prediction matches a ground truth when IoU >= 0.5.
  wrong class : a face is found, but with another class
  miss        : no box at all on a labelled face
  extra       : a box with no labelled face under it (or a second box on the same face)
"""
import csv, sys
import cv2
import numpy as np
from common import NAMES, REPO, WORK, images, iou, read_boxes

COL = [(0, 165, 255), (0, 0, 255), (0, 170, 0)]     # none, bad, good


def match(gt, pr, thr=0.5):
    """Greedy matching, same-class pairs first. Returns {gt: pred}."""
    m, pairs = {}, []
    if len(gt) and len(pr):
        M = iou(gt, pr)
        pairs = [(gt[i, 0] == pr[j, 0], M[i, j], i, j) for i, j in zip(*np.where(M >= thr))]
    for _, _, i, j in sorted(pairs, reverse=True):
        if i not in m and j not in m.values():
            m[i] = j
    return m


def find(run, split="test", conf=0.25):
    out = []
    for f in images(split):
        gt, pr = read_boxes(f.with_suffix(".txt")), read_boxes(WORK / f"runs/test/{run}/labels/{f.stem}.txt", conf)
        h, w = cv2.imread(str(f)).shape[:2]
        px = lambda b: round(float(np.sqrt((b[3]-b[1])*w * (b[4]-b[2])*h) * 640 / max(h, w)), 1)   # side at 640
        m = match(gt, pr)
        for i, g in enumerate(gt):
            if i not in m:
                out.append(("miss", f, NAMES[int(g[0])], "-", 0, px(g), g))
            elif g[0] != pr[m[i], 0]:
                p = pr[m[i]]
                out.append(("wrong class", f, NAMES[int(g[0])], NAMES[int(p[0])], round(p[5], 2), px(g), g))
        for j, p in enumerate(pr):
            if j not in m.values():
                out.append(("extra", f, "-", NAMES[int(p[0])], round(p[5], 2), px(p), p))
    return out


def hide_faces(im, f, run):
    """Pixelate every labelled or predicted face (figures of the public repository)."""
    h, w = im.shape[:2]
    extra = [[0, 0, 0, .36, .25, 1]] if f.stem == "backlight_01" else []          # a passer-by without label
    for B in (extra, read_boxes(f.with_suffix(".txt")), read_boxes(WORK / f"runs/test/{run}/labels/{f.stem}.txt", 0.05)):
        for b in B:
            dx, dy = .15*(b[3]-b[1]), .15*(b[4]-b[2])
            x0, x1 = int(max(b[1]-dx, 0)*w), int(min(b[3]+dx, 1)*w) + 1
            y0, y1 = int(max(b[2]-dy, 0)*h), int(min(b[4]+dy, 1)*h) + 1
            c = im[y0:y1, x0:x1]
            im[y0:y1, x0:x1] = cv2.resize(cv2.resize(c, (6, 6), interpolation=cv2.INTER_AREA), c.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    return im


def crop(e, run, conf=0.25, side=330, hide=False):
    """Crop around an error. Solid box = label, dashed look (thin) = prediction."""
    kind, f, *_ , b = e
    im = cv2.imread(str(f)); h, w = im.shape[:2]
    if hide:
        hide_faces(im, f, run)
    cx, cy = (b[1]+b[3])/2*w, (b[2]+b[4])/2*h
    r = max((b[3]-b[1])*w, (b[4]-b[2])*h, 24) * 1.6
    x0, y0 = int(max(cx-r, 0)), int(max(cy-r, 0))
    c = im[y0:int(min(cy+r, h)), x0:int(min(cx+r, w))]
    s = side / max(c.shape[:2])
    c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    t = np.full((side, side, 3), 255, np.uint8); t[:c.shape[0], :c.shape[1]] = c
    pt = lambda x, y: (int((x*w-x0)*s), int((y*h-y0)*s))
    for g in read_boxes(f.with_suffix(".txt")):
        cv2.rectangle(t, pt(g[1], g[2]), pt(g[3], g[4]), COL[int(g[0])], 4)
    for p in read_boxes(WORK / f"runs/test/{run}/labels/{f.stem}.txt", conf):
        cv2.rectangle(t, pt(p[1], p[2]), pt(p[3], p[4]), (255, 255, 255), 3)
        cv2.rectangle(t, pt(p[1], p[2]), pt(p[3], p[4]), COL[int(p[0])], 1)
    return t


if __name__ == "__main__":
    run = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    E = find(run)
    out = REPO / "results" / f"errors_{run}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["id", "type", "image", "label", "prediction", "confidence", "face_px_at_640"])
        for i, e in enumerate(E):
            w.writerow([i, e[0], e[1].name, *e[2:6]])
    for k in ("miss", "wrong class", "extra"):
        s = [e[5] for e in E if e[0] == k]
        print(f"{k:12s} {len(s):4d}   median face side {np.median(s) if s else 0:.0f} px (at 640)")
    print("saved", out.relative_to(REPO))
