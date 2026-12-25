"""Copy results.csv, the val.py plots and the cleaned logs of every run to results/runs/, then zip them."""
import contextlib, io, re, shutil, zipfile
from common import LOGS, REPO, WORK
from experiments import show

out = REPO / "results/runs"
shutil.rmtree(out, ignore_errors=True)
for d in sorted((WORK / "runs/test").iterdir()):
    if not (d / ".done").exists():
        continue
    o = out / d.name
    o.mkdir(parents=True)
    name = re.sub(r"_(photos|oldtest|own)$", "", d.name)                    # Task D: one training, two test sets
    tr = WORK / "runs/train" / name
    for f in [tr / "results.csv", *tr.glob("results.png"), *tr.glob("results.svg"), *d.glob("*curve.*"), *d.glob("confusion_matrix.*")]:
        if f.exists():
            shutil.copy(f, o)
    for step in ("train", "test"):
        log = LOGS / f"{step}_{name if step == 'train' else d.name}.log"
        if log.exists():
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                show(log)
            (o / f"{step}.log").write_text(buf.getvalue())

(out / "speed.log").write_text("".join(l + "\n" for l in (LOGS / "speed.log").read_text().splitlines() if "pre-process" in l))

with zipfile.ZipFile(REPO.parent / "results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(out.rglob("*")):
        if f.is_file():
            z.write(f, f.relative_to(out.parent))
    for f in sorted((WORK / "runs/test/baseline").glob("val_batch*")):       # example predictions, baseline only
        z.write(f, f"runs/baseline/{f.name}")
print(sum(p.is_dir() for p in out.iterdir()), "runs ->", out.relative_to(REPO), "and results.zip")
