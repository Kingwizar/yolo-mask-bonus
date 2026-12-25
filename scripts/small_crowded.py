"""Task E-2: recall and AP50 by face size and by crowding, on the test set."""
import sys
import cv2
import numpy as np
from common import images, iou, read_boxes, WORK


def collect(run, split="test", conf=0.25):
    """One row per labelled face: side in px at 640, faces in the image, found with the right class, found with any class."""
    rows = []
    for f in images(split):
        gt, pr = read_boxes(f.with_suffix(".txt")), read_boxes(WORK / f"runs/test/{run}/labels/{f.stem}.txt", conf)
        h, w = cv2.imread(str(f)).shape[:2]
        M = iou(gt, pr) if len(gt) and len(pr) else np.zeros((len(gt), len(pr)))
        found = []
        for same in (True, False):
            hit, used = set(), set()
            for _, i, j in sorted(((M[i, j], i, j) for i, j in zip(*np.where(M >= .5)) if not same or gt[i, 0] == pr[j, 0]), reverse=True):
                if i not in hit and j not in used:
                    hit.add(i); used.add(j)
            found.append(hit)
        rows += [(np.sqrt((g[3]-g[1])*w*(g[4]-g[2])*h)*640/max(h, w), len(gt), i in found[0], i in found[1]) for i, g in enumerate(gt)]
    return np.array(rows, float)


def table(runs):
    bins = [("< 16 px", lambda r: r[:, 0] < 16), ("16-32 px", lambda r: (r[:, 0] >= 16) & (r[:, 0] < 32)),
            ("> 32 px", lambda r: r[:, 0] >= 32), ("1-9 faces", lambda r: r[:, 1] < 10), ("10+ faces", lambda r: r[:, 1] >= 10)]
    data = {k: collect(k) for k in runs}
    for title, col in (("right class", 2), ("any class (localisation only)", 3)):
        print(f"\nfaces found at conf 0.25, IoU >= 0.5, {title}")
        print(f"{'':10s} {'faces':>5s} " + " ".join(f"{k:>12s}" for k in runs))
        for name, sel in bins:
            print(f"{name:10s} {sel(data[runs[0]]).sum():5d} " + " ".join(f"{int(d[sel(d)][:, col].sum()):12d}" for d in data.values()))


if __name__ == "__main__":
    table(sys.argv[1:] or ["baseline", "epochs100", "yolov8s", "yolo11s", "yolo26s", "yolo26s_e2e"])
