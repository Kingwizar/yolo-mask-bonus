"""Task D figures: zero-shot predictions with at least one error, plus the list of errors per scene.

python scripts/task_d_figure.py              MAFA photos -> task_d.png
python scripts/task_d_figure.py my_photos    my photos   -> task_d_own.png
Two versions: faces visible in private/ (not pushed), hidden in results/figures/.
"""
import sys
from collections import Counter
import cv2
import numpy as np
from common import FIG, NAMES, REPO, WORK, images, read_boxes
from errors import hide_faces, match

COL = [(0, 140, 255), (0, 0, 230), (0, 170, 0)]          # none orange, bad red, good green (BGR)
W, H = 330, 290
PICK = {"D": ["side_01", "side_02", "side_05", "night_02", "night_03", "glasses_01", "glasses_03", "cloth_03", "cloth_05", "backlight_02"],
        "P": ["cloth_01", "hand_01", "side_02", "indoor_04", "glasses_08"]}


def tile(f, gt, pr, title, run, hide):
    im = cv2.imread(str(f)); h, w = im.shape[:2]
    if hide:
        hide_faces(im, f, run)
    s = min(W/w, (H-26)/h); im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for B, t in ((gt, 4), (pr, 2)):
        for b in B:
            p = [int(b[1]*w*s), int(b[2]*h*s), int(b[3]*w*s), int(b[4]*h*s)]
            if t == 2:
                cv2.rectangle(im, (p[0]-3, p[1]-3), (p[2]+3, p[3]+3), (255, 255, 255), 3)
                cv2.rectangle(im, (p[0]-3, p[1]-3), (p[2]+3, p[3]+3), COL[int(b[0])], 1)
            else:
                cv2.rectangle(im, p[:2], p[2:], COL[int(b[0])], 3)
    out = np.full((H, W, 3), 255, np.uint8)
    out[:im.shape[0], :im.shape[1]] = im
    cv2.putText(out, title, (4, H-8), cv2.FONT_HERSHEY_SIMPLEX, .47, (25, 25, 25), 1, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    P = "P" if "my_photos" in sys.argv else "D"
    run, bad, n = f"{P}_zeroshot_all", {}, Counter()
    for f in images(f"{P}_all"):
        gt, pr = read_boxes(f.with_suffix(".txt")), read_boxes(WORK / f"runs/test/{run}/labels/{f.stem}.txt", 0.25)
        m, errs = match(gt, pr), []
        for i, g in enumerate(gt):
            p = int(pr[m[i], 0]) if i in m else None
            n[(f.stem.split("_")[0], NAMES[int(g[0])], "ok" if p == g[0] else "missed" if p is None else "-> " + NAMES[p])] += 1
            if p != g[0]:
                errs.append(f"{NAMES[int(g[0])]} {'missed' if p is None else '-> ' + NAMES[p]}")
        n[(f.stem.split("_")[0], "-", "extra box")] += len(pr) - len(m)
        if errs:
            bad[f.stem] = (f, gt, pr, f"{f.stem}: {errs[0]}" + (f" (+{len(errs)-1})" if len(errs) > 1 else ""), run)
    for k, v in sorted(n.items()):
        if k[2] != "ok" and v:
            print(*k, v)
    pick = [k for k in PICK[P] if k in bad] + [k for k in sorted(bad) if k not in PICK[P]]
    pick = pick[:len(PICK[P])]
    for hide, out in ((False, REPO / "private"), (True, FIG)):
        out.mkdir(exist_ok=True)
        t = [tile(*bad[k], hide) for k in pick]
        cv2.imwrite(str(out / ("task_d.png" if P == "D" else "task_d_own.png")), np.vstack([np.hstack(t[i:i+5]) for i in range(0, len(t), 5)]))
