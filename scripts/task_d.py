"""Task D: test the baseline on my own photos and on photos from another source, then fine-tune it on 20 of them.

python scripts/task_d.py fetch            36 photos of the MAFA dataset listed in data/web_photos.csv, with the human
                                          labels of FMLD (masked / incorrectly masked / unmasked face)
python scripts/task_d.py run              zero-shot, fine-tune, before / after

The same test with my own photos (runs are named P_* instead of D_*):
python scripts/task_d.py prepare <folder> fixes rotation, removes metadata (GPS); then label with LabelImg
python scripts/task_d.py run my_photos    photos of one session (data/my_photos.csv) stay on the same side of the split
python scripts/task_d.py sizes my_photos  zero-shot again at other --img values: effect of the face size

File names start with the scene (night_01, side_03, crowd_02 ...), used for the per-scene table.
Photos are in .gitignore: no face is pushed, only the label files are.
"""
import csv, io, random, re, shutil, sys, urllib.request, zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from PIL import Image, ImageOps
from common import REPO, WORK, images, metrics, read_boxes
from experiments import CFG, LOGS, Y5, call
from errors import match

CLASSES = ["none", "bad", "good"]
FMLD = {"incorrectly_masked_face": 0, "unmasked_face": 1, "masked_face": 2}
EPOCHS = 15


def fetch():
    out = REPO / "web_photos"
    out.mkdir(exist_ok=True)
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    z = WORK / "FMLD_annotations.zip"
    if not z.exists():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/borutb-fri/FMLD/main/FMLD_annotations.zip", z)
    z = zipfile.ZipFile(z)
    for r in csv.DictReader(open(REPO / "data/web_photos.csv")):
        if not (out / f"{r['name']}.jpg").exists():
            url = "https://www.kaggle.com/api/v1/datasets/download/rahulmangalampalli/mafa-data/test-images%2Fimages%2F" + r["mafa_file"]
            Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=60).read())).convert("RGB").save(out / f"{r['name']}.jpg", quality=95)
        x = ET.fromstring(z.read(f"FMLD_annotations/test/{Path(r['mafa_file']).stem}.xml"))
        W, H = int(x.findtext("size/width")), int(x.findtext("size/height"))
        assert Image.open(out / f"{r['name']}.jpg").size == (W, H)
        lines = []
        for o in x.iter("object"):
            x1, y1, x2, y2 = (float(o.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
            x1, x2, y1, y2 = max(x1, 0), min(x2, W), max(y1, 0), min(y2, H)
            lines.append(f"{FMLD[o.findtext('name')]} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        (out / f"{r['name']}.txt").write_text("\n".join(lines) + "\n")
    print(len(list(out.glob("*.jpg"))), "photos in", out.name)


def prepare(src):
    out = REPO / "my_photos"
    out.mkdir(exist_ok=True)
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    files = sorted(f for f in Path(src).iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for f in files:
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        im.thumbnail((1600, 1600))
        im.save(out / (re.sub(r"[^A-Za-z0-9_]", "_", f.stem) + ".jpg"), quality=92)
    print(len(files), "photos ready, now:  labelImg my_photos my_photos/classes.txt my_photos")


def check(folder):
    names = (folder / "classes.txt").read_text().split()
    assert names[:3] == CLASSES, f"classes.txt is {names}, it must be {CLASSES}: labels would be swapped"
    ph = sorted(folder.glob("*.jpg"))
    missing = [p.name for p in ph if not p.with_suffix(".txt").exists()]
    assert len(ph) >= 30, f"only {len(ph)} photos, 30 are required"
    assert not missing, f"not labelled: {missing}"
    out = REPO / "data" / f"{folder.name}_labels"
    out.mkdir(parents=True, exist_ok=True)
    for p in [*ph, folder / "classes"]:
        shutil.copy(p.with_suffix(".txt"), out)
    n = [sum(int(b[0]) == k for p in ph for b in read_boxes(p.with_suffix(".txt"))) for k in range(3)]
    print(f"{len(ph)} photos, faces: none={n[0]} bad={n[1]} good={n[2]}")
    return ph


def evaluate(tag, weights, yaml, img=640):
    cmd = [sys.executable, Y5 / "val.py", "--weights", weights, "--data", CFG / f"{yaml}.yaml", "--task", "test", "--img", img,
           "--save-txt", "--save-conf", "--project", WORK / "runs/test", "--name", tag, "--exist-ok"]
    assert call(cmd, LOGS / f"test_{tag}.log", WORK / f"runs/test/{tag}/.done"), f"test {tag} failed, see its log"
    return metrics(LOGS / f"test_{tag}.log")


def scenes(tag, split):
    """Per scene: faces found with the right class / labelled faces, at conf 0.25."""
    ok, n = defaultdict(int), defaultdict(int)
    for f in images(split):
        s = f.stem.split("_")[0]
        gt, pr = read_boxes(f.with_suffix(".txt")), read_boxes(WORK / f"runs/test/{tag}/labels/{f.stem}.txt", 0.25)
        n[s] += len(gt)
        ok[s] += sum(gt[i, 0] == pr[j, 0] for i, j in match(gt, pr).items())
    return {s: (int(ok[s]), n[s]) for s in sorted(n)}


def split20(ph, folder):
    """20 photos for training, the others held out. With a session file, a session is never cut in two."""
    f = REPO / f"data/{folder}.csv"
    rows = list(csv.DictReader(open(f)))
    if "session" not in rows[0]:
        random.Random(42).shuffle(ph)
        return ph[:20], ph[20:]
    session = {r["name"]: r["session"] for r in rows}
    groups = sorted(set(session.values()))
    random.Random(42).shuffle(groups)
    te = []
    for g in groups:
        new = [p for p in ph if session[p.stem] == g]
        if len(te) + len(new) <= len(ph) - 20:
            te += new
    return [p for p in ph if p not in te], te


def run(folder="web_photos"):
    ph = check(REPO / folder)
    P, plus = ("D", "plus20") if folder == "web_photos" else ("P", "plus20_own")
    tr, te = split20(ph, folder)
    print("held out:", " ".join(p.stem for p in te))
    lists = {f"{P}_all": ph, f"{P}_test": te, f"train_{plus}": images("train") + tr}
    for k, v in lists.items():
        (CFG / f"{k}.txt").write_text("".join(f"{p}\n" for p in v))
    for y, t, s in ((f"data_{P}_all", "train", f"{P}_all"), (f"data_{P}_test", "train", f"{P}_test"), (f"data_{plus}", f"train_{plus}", "test")):
        (CFG / f"{y}.yaml").write_text(f"train: {CFG}/{t}.txt\nval: {CFG}/val.txt\ntest: {CFG}/{s}.txt\nnc: 3\nnames: {CLASSES}\n")

    base = WORK / "runs/train/baseline/weights/best.pt"
    res = {"zero-shot, all photos": evaluate(f"{P}_zeroshot_all", base, f"data_{P}_all"),
           "before, held-out photos": evaluate(f"{P}_before", base, f"data_{P}_test")}
    seeds = {}
    for title, name, data in (("+20 photos", f"{P}_finetune", f"data_{plus}"), ("control", "D_control", "data_split")):   # control: no new photo
        for seed in (0, 1, 2):
            tag = name + (f"_s{seed}" if seed else "")
            ok = call([sys.executable, Y5 / "train.py", "--img", 640, "--epochs", EPOCHS, "--batch-size", 16, "--data", CFG / f"{data}.yaml",
                       "--weights", base, "--cache", "--workers", 4, "--seed", seed, "--project", WORK / "runs/train", "--name", tag, "--exist-ok"],
                      LOGS / f"train_{tag}.log", WORK / f"runs/train/{tag}/.done")
            assert ok, f"training {tag} did not finish, see its log"
            w = WORK / f"runs/train/{tag}/weights/best.pt"
            for where, y in (("held-out photos", f"data_{P}_test"), ("original test set", "data_split")):
                r = evaluate(f"{tag}_{'oldtest' if y == 'data_split' else 'photos' if P == 'D' else 'own'}", w, y)
                seeds.setdefault(f"{title}, {where}", []).append(r)
    res["before, original test set"] = metrics(LOGS / "test_baseline.log")

    print(f"\n{'':38s}{'P':>7s}{'R':>7s}{'mAP50':>8s}{'mAP50-95':>10s}   AP50 none / bad / good")
    for k, v in [*res.items(), *((f"{k}, seed {i}", v) for k, l in seeds.items() for i, v in enumerate(l))]:
        a = v["all"]
        print(f"{k:38s}{a['P']:7.3f}{a['R']:7.3f}{a['mAP50']:8.3f}{a['mAP50-95']:10.3f}   " + " / ".join(f"{v[c]['mAP50']:.3f}" if c in v else "-" for c in CLASSES))
    print("\nmean +- sd of the 3 seeds")
    for k, l in seeds.items():
        m = lambda c, x: f"{mean(v[c][x] for v in l):.3f} +- {stdev(v[c][x] for v in l):.3f}"
        print(f"{k:30s} mAP50 {m('all', 'mAP50')}   mAP50-95 {m('all', 'mAP50-95')}   " + "   ".join(f"{c} {m(c, 'mAP50')}" for c in CLASSES if c in l[0]))
    print("\ncorrect faces per scene (conf 0.25)")
    for title, tag, split in (("zero-shot, all photos", f"{P}_zeroshot_all", f"{P}_all"), ("before, held-out", f"{P}_before", f"{P}_test"),
                              *((f"{t}, seed {i}", f"{n}{f'_s{i}' if i else ''}_{'photos' if P == 'D' else 'own'}", f"{P}_test")
                                for t, n in (("+20 photos", f"{P}_finetune"), ("control", "D_control")) for i in range(3))):
        r = scenes(tag, split)
        print(f"  {title:22s} {sum(a for a, _ in r.values())}/{sum(b for _, b in r.values())}:  " + "  ".join(f"{s} {a}/{b}" for s, (a, b) in r.items()))


def sizes(folder="my_photos"):
    P = "D" if folder == "web_photos" else "P"
    base = WORK / "runs/train/baseline/weights/best.pt"
    for img in (640, 320, 960, 1280):
        tag = f"{P}_zeroshot_all" + (f"_{img}" if img != 640 else "")
        m, r = evaluate(tag, base, f"data_{P}_all", img), scenes(tag, f"{P}_all")
        big = [(b[3]-b[1]) for f in images(f"{P}_all") for b in read_boxes(f.with_suffix(".txt"))]
        print(f"SIZE {img}: AP50 bad {m['bad']['mAP50']:.3f}, right at conf 0.25: {sum(a for a, _ in r.values())}/{len(big)}")


if __name__ == "__main__":
    {"sizes": sizes, "fetch": fetch, "prepare": prepare, "run": run}[sys.argv[1]](*sys.argv[2:])
