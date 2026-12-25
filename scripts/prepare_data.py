"""Build the YOLO dataset and the two splits used in the report.

Input : images with their original file names + either the Lab's XML label folder
        (--xml) or the CSV version of the same annotations (default).
Output: <out>/yolo/<i>.jpg + <i>.txt   (i = rank of the original file name, like the Lab)
        <out>/cfg_mask/*.txt   image lists read by YOLO (data/splits/ keeps a copy without paths)
          train, val, test        70/15/15, shuffled, seed 42  (Task A)
          lab_train, lab_test     first 80 % / last 20 %, no shuffle (original Lab)
          train_oversample        rare-class images repeated (Task B)
          train_25, train_50      subsets of train (Task C)
        <out>/cfg_mask/*.yaml  dataset files: data_split.yaml (Task A), data_lab.yaml (Lab), ...
"""
import argparse, csv, glob, os, random, shutil, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
import numpy as np
from PIL import Image

CLASSES = {"none": 0, "bad": 1, "good": 2}   # same order as the Lab's data.yaml
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_csv(folder):
    ann = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        for r in csv.DictReader(open(f)):
            ann[r["filename"]].append((r["label"], int(r["width"]), int(r["height"]),
                                       *[int(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")]))
    return ann


def read_xml(folder):
    ann = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(folder, "*.xml"))):
        root = ET.parse(f).getroot()
        w, h = int(root.findtext("size/width")), int(root.findtext("size/height"))
        for o in root.iter("object"):
            b = o.find("bndbox")
            ann[root.findtext("filename")].append(
                (o.findtext("name"), w, h, *[int(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]))
    return ann


def dhash(im):
    """64-bit difference hash: the same photo saved at another size gives the same bits."""
    g = np.asarray(im.convert("L").resize((9, 8), Image.BOX), dtype=int)
    return (g[:, 1:] > g[:, :-1]).ravel()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--xml", help="Lab label folder (XML). Default: data/annotations/*.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--repeat", type=int, default=4, help="copies of each rare-class image (Task B)")
    a = p.parse_args()

    ann = read_xml(a.xml) if a.xml else read_csv(os.path.join(HERE, "data/annotations"))
    yolo = os.path.abspath(os.path.join(a.out, "yolo"))
    shutil.rmtree(yolo, ignore_errors=True)
    os.makedirs(yolo)

    skipped, items, seen = Counter(), [], []
    for name in sorted(ann):
        src = os.path.join(a.images, name)
        if not os.path.exists(src):
            skipped["image file missing"] += 1
            continue
        im = Image.open(src)
        W, H = im.size
        if any((w, h) != (W, H) for _, w, h, *_ in ann[name]):
            skipped["label size != image size"] += 1
            continue
        h = dhash(im)
        if any((h != k).sum() <= 1 for k in seen):   # same photo twice: would leak between splits
            skipped["duplicate photo"] += 1
            continue
        seen.append(h)
        lines = []
        for c, _, _, x1, y1, x2, y2 in ann[name]:
            x1, x2, y1, y2 = max(x1, 0), min(x2, W), max(y1, 0), min(y2, H)
            if x2 <= x1 or y2 <= y1 or c not in CLASSES:
                skipped["bad box (image kept)"] += 1
                continue
            lines.append(f"{CLASSES[c]} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        i = len(items)
        im.convert("RGB").save(f"{yolo}/{i}.jpg", quality=95)
        open(f"{yolo}/{i}.txt", "w").write("\n".join(lines) + "\n")
        items.append((name, [int(l[0]) for l in lines]))
    n = len(items)
    print(f"{n} images kept; skipped: {dict(skipped)}")

    sp = os.path.join(HERE, "data/splits")
    os.makedirs(sp, exist_ok=True)

    cfg = os.path.abspath(os.path.join(a.out, "cfg_mask"))
    os.makedirs(cfg, exist_ok=True)

    def write(fname, idx):
        open(f"{cfg}/{fname}.txt", "w").write("".join(f"{yolo}/{i}.jpg\n" for i in idx))
        open(f"{sp}/{fname}.txt", "w").write("".join(f"{i}.jpg\n" for i in idx))
        c = Counter(k for i in idx for k in items[i][1])
        print(f"{fname:17s} {len(idx):4d} images  none={c[0]:4d} bad={c[1]:4d} good={c[2]:4d}")

    with open(f"{sp}/index.csv", "w", newline="") as f:
        csv.writer(f).writerows([("id", "original_name")] + [(i, x[0]) for i, x in enumerate(items)])

    # Lab split: name order, first 80 % train, rest used as val AND test
    cut = int(n * 0.8)
    write("lab_train", range(cut)); write("lab_test", range(cut, n))

    # Task A split: shuffled, 70/15/15
    idx = list(range(n))
    random.Random(42).shuffle(idx)
    a1, a2 = int(n * 0.70), int(n * 0.85)
    train, val, test = idx[:a1], idx[a1:a2], idx[a2:]
    write("train", train); write("val", val); write("test", test)

    # Task B: repeat the training images that contain the rare class
    write("train_oversample", train + [i for i in train if 0 in items[i][1]] * (a.repeat - 1))
    # Task C: less data (train is already shuffled, so a prefix is a random subset)
    write("train_25", train[:a1 // 4]); write("train_50", train[:a1 // 2])

    def yaml(fname, tr, va, te):
        open(f"{cfg}/{fname}.yaml", "w").write(
            f"train: {cfg}/{tr}.txt\nval: {cfg}/{va}.txt\ntest: {cfg}/{te}.txt\n\n"
            "nc: 3\nnames: ['none', 'bad', 'good']  # half-worn, no mask, mask\n")
    yaml("data_split", "train", "val", "test")
    yaml("data_lab", "lab_train", "lab_test", "lab_test")      # the Lab's mistake: val = test
    for v in ("oversample", "25", "50"):
        yaml(f"data_{v}", f"train_{v}", "val", "test")         # only train changes


if __name__ == "__main__":
    main()
