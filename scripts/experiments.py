"""All trainings / evaluations of the report, from one table of settings.

  python scripts/experiments.py train baseline      train one run
  python scripts/experiments.py test  baseline      evaluate its best.pt on the test set
  python scripts/experiments.py speed baseline ...  pre / inference / post time, all models in one go
  python scripts/experiments.py clean baseline      test set without the scenes also seen in train (same_photo.py)
  python scripts/experiments.py list

A step that is already finished is not run again: its saved log is printed instead.
"""
import os, re, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("WORK", REPO.parent / "work")).resolve()
Y5, CFG, LOGS = WORK / "yolov5", WORK / "cfg_mask", WORK / "logs"

BASE = dict(model="yolov5s", weights="yolov5s.pt", img=640, epochs=30, batch=16, data="data_split", seed=0, workers=8)
EXP = {
    "baseline":      {},                                                  # Task A
    "lab_v5m":       dict(data="data_lab", model="yolov5m", weights="yolov5m.pt"),  # original Lab split and model
    "lab_v5m_scratch": dict(data="data_lab", model="yolov5m", weights="", workers=4),   # same, no pretraining (as on the Lab slides)
    "lab_v5s":       dict(data="data_lab"),                               # Lab split, baseline model
    "oversample":    dict(data="data_oversample"),                        # Task B
    "size_n":        dict(model="yolov5n", weights="yolov5n.pt"),         # Task C: one change each
    "size_m":        dict(model="yolov5m", weights="yolov5m.pt"),
    "img416":        dict(img=416),
    "img832":        dict(img=832, workers=4),                            # 4 loaders: 8 GB of RAM is not enough for 8
    "scratch":       dict(weights="", workers=4),
    "epochs100":     dict(epochs=100),
    "data25":        dict(data="data_25"),
    "data50":        dict(data="data_50"),
    "yolov8s":       dict(model="yolov8s", weights="yolov8s.pt"),         # Task E
    "yolo11s":       dict(model="yolo11s", weights="yolo11s.pt"),
    "yolo26s":       dict(model="yolo26s", weights="yolo26s.pt"),
    "yolo26s_e2e":   dict(model="yolo26s", use="yolo26s", extra=", nms=False"),  # same weights, NMS-free head
    "cls10":         dict(cls=5.0, workers=4),                            # YOLOv5 with a 10 times larger class loss
    "yolov8s_sgd":   dict(model="yolov8s", weights="yolov8s.pt", train=", optimizer='SGD', lr0=0.01"),   # same optimizer as YOLOv5
    "baseline_s1":   dict(seed=1),                                        # repeats: how big is the noise?
    "baseline_s2":   dict(seed=2),
    "oversample_s1": dict(data="data_oversample", seed=1),
    "oversample_s2": dict(data="data_oversample", seed=2),
}


def is_v5(c):
    return c["model"].startswith("yolov5")


def call(cmd, log, done):
    """Run cmd, keep its output in a log file, or print the saved log if it is already done."""
    log.parent.mkdir(parents=True, exist_ok=True)
    if not done.exists():
        t0 = time.time()
        env = {**os.environ, "WANDB_MODE": "disabled", "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore",
               "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",           # torch >= 2.6 refuses YOLOv5 v6.2 checkpoints otherwise
               "YOLO_CONFIG_DIR": str(WORK)}
        with open(log, "wb") as f:
            f.write(("$ " + " ".join(str(c) if str(c) else "''" for c in cmd) + "\n").encode())
            f.flush()
            rc = subprocess.run([str(c) for c in cmd], cwd=WORK, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
            f.write(f"\n[exit code {rc}, wall time {time.time()-t0:.0f} s]\n".encode())
        if rc == 0:
            done.write_text("ok\n")
    show(log)
    return done.exists()


def show(log):
    """Print a log without the hundreds of progress-bar refreshes."""
    last = None
    for line in log.read_text(errors="replace").split("\n"):
        parts = [x for x in line.split("\r") if x.strip()]
        line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", parts[-1]) if parts else ""
        bar = re.split(r"\d+% ?[|━╸─]", line)[0] if re.search(r"\d% ?[|━╸─]", line) else None       # text before a progress bar
        if bar is not None and ("100%" not in line or bar == last):
            continue
        last = bar
        if line.strip() and not re.search(r"FutureWarning|'half' is deprecated|^\s*(with |x = |ckpt = |scaler = )|git |rev-list|'--'", line):
            print(line.replace(str(WORK), "work").replace(str(REPO), ".").replace(str(Path.home()), "~")[:200])


def train(name):
    c = {**BASE, **EXP[name]}
    w = WORK / "weights" / c["weights"] if c["weights"] else ""
    if is_v5(c):
        cmd = [sys.executable, Y5 / "train.py", "--img", c["img"], "--epochs", c["epochs"], "--batch-size", c["batch"],
               "--data", CFG / f"{c['data']}.yaml", "--weights", w, "--seed", c["seed"], "--cache", "--workers", c["workers"],
               "--project", WORK / "runs/train", "--name", name, "--exist-ok"]
        if "cls" in c:                                                    # hyp file with another class-loss weight
            hyp = (Y5 / "data/hyps/hyp.scratch-low.yaml").read_text()
            (CFG / f"hyp_{name}.yaml").write_text(re.sub(r"(?m)^cls: 0\.5", f"cls: {c['cls']}", hyp))
            cmd += ["--hyp", CFG / f"hyp_{name}.yaml"]
        if not c["weights"]:
            cmd += ["--cfg", f"{c['model']}.yaml"]
    else:
        code = (f"from ultralytics import YOLO; YOLO(r'{w}').train(data=r'{CFG / (c['data'] + '.yaml')}', "
                f"imgsz={c['img']}, epochs={c['epochs']}, batch={c['batch']}, seed={c['seed']}, cache='ram', workers=4, "
                f"project=r'{WORK / 'runs/train'}', name='{name}', exist_ok=True{c.get('train', '')})")
        cmd = [sys.executable, "-c", code]
    return call(cmd, LOGS / f"train_{name}.log", WORK / f"runs/train/{name}/.done")


def test(name, data=None, tag=""):
    c = {**BASE, **EXP[name]}
    best = WORK / f"runs/train/{c.get('use', name)}/weights/best.pt"
    if is_v5(c):
        cmd = [sys.executable, Y5 / "val.py", "--weights", best, "--data", CFG / f"{data or c['data']}.yaml", "--task", "test",
               "--img", c["img"], "--workers", 4, "--save-txt", "--save-conf", "--project", WORK / "runs/test", "--name", name + tag, "--exist-ok"]
    else:
        code = (f"from ultralytics import YOLO; YOLO(r'{best}').val(data=r'{CFG / ((data or c['data']) + '.yaml')}', split='test', "
                f"imgsz={c['img']}, save_txt=True, save_conf=True, project=r'{WORK / 'runs/test'}', name='{name + tag}', exist_ok=True{c.get('extra', '')})")
        cmd = [sys.executable, "-c", code]
    return call(cmd, LOGS / f"test_{name}{tag}.log", WORK / f"runs/test/{name}{tag}/.done")


def clean(name):
    """Same test without the images that share a scene with train or val (see same_photo.py)."""
    return test(name, "data_clean", "_clean")


def speed(names):
    """Batch 1, FP16, on the val images (the test set is not reused). See scripts/speed.py."""
    (WORK / "runs/speed").mkdir(parents=True, exist_ok=True)
    return call([sys.executable, REPO / "scripts/speed.py", *names], LOGS / "speed.log", WORK / "runs/speed/.done")


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for k, v in EXP.items():
            print(f"{k:14s} {v or 'reference settings: ' + str(BASE)}")
    elif sys.argv[1] == "speed":
        sys.exit(0 if speed(sys.argv[2:]) else 1)
    else:
        ok = [{"train": train, "test": test, "clean": clean}[sys.argv[1]](n) for n in sys.argv[2:]]
        sys.exit(0 if all(ok) else 1)
