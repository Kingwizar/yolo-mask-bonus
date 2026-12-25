"""Test images that show the same scene as a train or val image (other crop, other shot): ORB matches + one geometric transform.

dHash in prepare_data.py only removes near-identical files. Writes data/splits/test_leak.csv and the "clean" test set without
these images, then:  python scripts/experiments.py clean baseline
"""
import csv
from multiprocessing import Pool
import cv2
import numpy as np
from common import REPO, images
from experiments import CFG

MIN = 20                              # clear gap: 10 images have 20 to 299 matched points, all others 10 or fewer
BY_EYE = {"618.jpg", "623.jpg"}        # same person and place as 617, 619, 620, 622, 624 (train / val), other pose

cv2.setNumThreads(1)


def feat(f):
    im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    s = 480 / max(im.shape)
    k, d = ORB.detectAndCompute(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), None)
    return np.float32([p.pt for p in k]), d


def inliers(a, b):
    """Number of key points of a found in b with the same scale + shift + rotation."""
    if a[1] is None or b[1] is None or min(len(a[1]), len(b[1])) < 20:
        return 0
    m = [p[0] for p in BF.knnMatch(a[1], b[1], k=2) if len(p) == 2 and p[0].distance < .75 * p[1].distance]
    if len(m) < 12:
        return 0
    A, inl = cv2.estimateAffinePartial2D(a[0][[x.queryIdx for x in m]], b[0][[x.trainIdx for x in m]], ransacReprojThreshold=4)
    return 0 if A is None or not .2 < np.hypot(A[0, 0], A[1, 0]) < 5 else int(inl.sum())


ORB, BF = cv2.ORB_create(400), cv2.BFMatcher(cv2.NORM_HAMMING)
F, other = {}, []


def closest(t):
    n, s, f = max((inliers(F[t], F[f]), s, f) for s, f in other)
    return t.name, f.name, s, n


if __name__ == "__main__":
    test, other = images("test"), [(s, f) for s in ("train", "val") for f in images(s)]
    F = {f: feat(f) for f in [*test, *(f for _, f in other)]}
    with Pool(4) as p:                                    # fork: the workers share F
        rows = sorted(p.map(closest, test, chunksize=5), key=lambda r: -r[3])
    with open(REPO / "data/splits/test_leak.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["test_image", "closest_image", "split", "matched_points"]); w.writerows(rows)
    print("\n".join(f"{a:10s} {b:10s} {c:6s} {n}" for a, b, c, n in rows[:45]))
    leak = {r[0] for r in rows if r[3] >= MIN} | BY_EYE
    clean = [t for t in test if t.name not in leak]
    (REPO / "data/splits/test_clean.txt").write_text("".join(f"{t.name}\n" for t in clean))
    (CFG / "test_clean.txt").write_text("".join(f"{t}\n" for t in clean))
    y = (CFG / "data_split.yaml").read_text()
    (CFG / "data_clean.yaml").write_text("\n".join(f"test: {CFG}/test_clean.txt" if l.startswith("test:") else l for l in y.splitlines()) + "\n")
    print(len(leak), "test images share a scene with train or val;", len(clean), "left")
