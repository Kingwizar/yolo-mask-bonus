#!/bin/bash
# Every run of the report, one after the other (parallel runs would falsify the training times).
cd "$(dirname "$0")/.." ; PY=${PY:-python}
SPEED="baseline size_n size_m img416 img832 scratch epochs100 data50 data25 yolov8s yolo11s yolo26s yolo26s_e2e"
RUNS=${@:-"baseline lab_v5m lab_v5m_scratch lab_v5s oversample cls10 size_n size_m img416 img832 scratch epochs100 data25 data50 yolov8s yolov8s_sgd yolo11s yolo26s baseline_s1 baseline_s2 oversample_s1 oversample_s2"}
for r in $RUNS; do
  $PY scripts/experiments.py train $r > /dev/null && $PY scripts/experiments.py test $r > /dev/null && echo "$(date +%H:%M) $r ok" || echo "$(date +%H:%M) $r FAILED"
done
[ -f "${WORK:-../work}/runs/train/yolo26s/weights/best.pt" ] && $PY scripts/experiments.py test yolo26s_e2e > /dev/null && echo "yolo26s_e2e ok"
$PY scripts/experiments.py speed $SPEED > /dev/null || echo "speed FAILED"
$PY scripts/same_photo.py > /dev/null && $PY scripts/experiments.py clean baseline oversample epochs100 cls10 yolov8s yolov8s_sgd yolo11s yolo26s > /dev/null || echo "clean FAILED"
$PY scripts/task_d.py fetch && $PY scripts/task_d.py run > /dev/null || echo "task D FAILED"
echo "queue finished"
