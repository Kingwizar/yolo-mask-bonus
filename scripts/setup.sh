#!/bin/bash
# Download everything the runs need into $WORK (default ../work): YOLOv5 v6.2, weights, images.
# Usage: bash scripts/setup.sh [path/to/medical-masks-dataset.zip]   (the Lab zip, if you have it)
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"; WORK="${WORK:-$REPO/../work}"; mkdir -p "$WORK/weights"
bash "$REPO/scripts/setup_yolov5.sh" "$WORK/yolov5"
cd "$WORK/weights"
for w in yolov5n yolov5s yolov5m; do [ -f $w.pt ] || curl -sfL -o $w.pt https://github.com/ultralytics/yolov5/releases/download/v6.2/$w.pt & done
for w in yolov8s yolo11s yolo26s; do [ -f $w.pt ] || curl -sfL -o $w.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/$w.pt & done
wait; echo "weights: $(ls | tr '\n' ' ')"
cd "$WORK"
if [ -n "$1" ]; then                       # original Lab zip: images/ + labels/*.xml
  rm -rf lab_zip && mkdir lab_zip && unzip -q "$1" -d lab_zip
  python "$REPO/scripts/prepare_data.py" --images lab_zip/images --xml lab_zip/labels --out .
else                                       # public copy of the same images + data/annotations/*.csv
  if [ ! -d images_src/data/images ]; then
    git clone -q --depth 1 --filter=blob:none --no-checkout https://github.com/5starkarma/no-mask.git images_src
    cd images_src && git sparse-checkout set --no-cone '/data/images/*.jpg' '/data/images/*.jpeg' '/data/images/*.png' '!/data/images/*/' && git checkout -q && cd ..
  fi
  python "$REPO/scripts/prepare_data.py" --images images_src/data/images --out .
fi
