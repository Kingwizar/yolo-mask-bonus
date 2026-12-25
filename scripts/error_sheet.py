"""Task B: contact sheet of the errors I selected, with the cause I gave each one.

results/error_causes.csv : id,type,cause,order_in_figure     (id = row of results/errors_baseline.csv)
Thick box = label, thin box = prediction; orange = none, red = bad, green = good.
Without that file, every error is drawn in numbered sheets so they can be looked at and sorted.
"""
import csv, sys
from collections import Counter
import cv2
import numpy as np
from common import FIG, REPO
from errors import crop, find

SIDE = 330


def tile(e, run, title, sub, hide=False):
    t = np.full((SIDE + 72, SIDE, 3), 255, np.uint8)
    t[:SIDE] = crop(e, run, side=SIDE, hide=hide)
    for k, (text, size, grey) in enumerate(((title, .62, 25), (sub, .56, 90), (f"{e[5]:.0f} px, image {e[1].stem}", .52, 90))):
        cv2.putText(t, text, (4, SIDE + 20 + 22*k), cv2.FONT_HERSHEY_SIMPLEX, size, (grey,)*3, 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def sheet(tiles, cols, out):
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0, len(tiles), cols)]))
    print(out.name if hasattr(out, 'name') else out)


def label(i, e):
    what = {"miss": f"miss: {e[2]}", "wrong class": f"{e[2]} -> {e[3]} {e[4]:.2f}", "extra": f"extra: {e[3]} {e[4]:.2f}"}[e[0]]
    return f"#{i} {what}"


if __name__ == "__main__":
    run, E, causes = "baseline", find("baseline"), REPO / "results/error_causes.csv"
    FIG.mkdir(parents=True, exist_ok=True)
    if causes.exists():
        rows = list(csv.DictReader(open(causes)))
        for (k, c), n in sorted(Counter((r["type"], r["cause"]) for r in rows).items(), key=lambda x: (x[0][0], -x[1])):
            print(f"{k:12s} {c:32s} {n:3d}")
        rows = sorted((r for r in rows if r["order_in_figure"]), key=lambda r: int(r["order_in_figure"]))
        for hide, out in ((False, REPO / "private"), (True, FIG)):         # private/ is not pushed: faces are visible there
            out.mkdir(exist_ok=True)
            sheet([tile(E[int(r["id"])], run, label(n, E[int(r["id"])]), r["cause"], hide) for n, r in enumerate(rows, 1)], 4, out / "errors.png")
    else:
        for k in range(0, len(E), 24):
            sheet([tile(E[i], run, label(i, E[i]), "") for i in range(k, min(k+24, len(E)))], 6, f"{sys.argv[1]}/errors_{k:03d}.jpg")
