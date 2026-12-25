# YOLO Bonus Challenge – mask detection

Follow-up to the YOLO Mask Lab (Prof. Chia-Yu Lin). Three classes: `none` = half-worn mask, `bad` = no mask, `good` = mask.

| Task | What | Where |
|---|---|---|
| A | shuffled 70/15/15 split, YOLOv5s baseline, search for scenes shared by train and test | `scripts/prepare_data.py`, `scripts/experiments.py`, `scripts/same_photo.py` |
| B | class balance, review of every test error, two fixes (oversampling, class loss) | `scripts/errors.py`, `scripts/error_sheet.py`, `results/error_causes.csv` |
| C | 8 one-change experiments | `scripts/experiments.py`, `scripts/plots.py` |
| D | 30 photos of me, then 36 public photos from another dataset (MAFA): zero-shot, then fine-tuning on 20 | `scripts/task_d.py`, `scripts/task_d_figure.py`, `data/my_photos*`, `data/web_photos*` |
| E | YOLOv8s, YOLO11s, YOLO26s | `scripts/experiments.py`, `scripts/speed.py`, `scripts/small_crowded.py` |

* `YOLO_Mask_Bonus.ipynb` – the notebook, with outputs
* `report/report.pdf` – the report (`python scripts/build_report.py --public` rebuilds it, needs Chrome and `pip install markdown`)
* `results/runs/<run>/` – `results.csv`, test metrics and plots of every run; `results/figures/` – figures of the report

## Run it

```bash
pip install ultralytics==8.4.250 thop seaborn pandas tensorboard "setuptools<80"
bash scripts/setup.sh                              # YOLOv5 v6.2, weights, images, splits  -> ../work
python scripts/experiments.py train baseline       # any name from:  python scripts/experiments.py list
python scripts/experiments.py test  baseline
python scripts/summary.py taskA
```

`bash scripts/queue.sh` runs everything (about 2 h 30 on an RTX 3070 Laptop, 8 GB). Versions used: Python 3.12, torch 2.5.1, YOLOv5 v6.2, ultralytics 8.4.250.

## Data

No original photo is stored in this repository, only labels and file lists. In the figures, the notebook and the report, faces are pixelated.

* **Lab images**: `setup.sh` downloads a public copy ([no-mask](https://github.com/5starkarma/no-mask)); the labels in `data/annotations/` come from [dl_class](https://github.com/huangjuite/dl_class). After removing duplicates, 662 images are left (the Lab slides say 682). With the Lab's own zip: `bash scripts/setup.sh medical-masks-dataset.zip`.
* **Task D, my photos**: 30 photos, not published; only the labels (`data/my_photos_labels/`, boxes placed by an AI assistant) and the results (`results/runs/P_*`) are here.
* **Task D, public photos**: 36 images of [MAFA](https://www.kaggle.com/datasets/rahulmangalampalli/mafa-data) with the labels of [FMLD](https://github.com/borutb-fri/FMLD), downloaded by `python scripts/task_d.py fetch`. They were not taken by me.
