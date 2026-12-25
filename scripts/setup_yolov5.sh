#!/bin/bash
# Clone YOLOv5 v6.2 and apply the small fixes needed with recent Python libraries.
# None of them changes the model, the loss or the way metrics are computed.
set -e
DIR=${1:-yolov5}
[ -d "$DIR" ] || git clone -q --depth 1 -b v6.2 https://github.com/ultralytics/yolov5.git "$DIR"
cd "$DIR"
# numpy >= 1.24 removed the np.int / np.float aliases
sed -i -E 's/np\.int\)/int)/g; s/np\.float\)/float)/g' utils/dataloaders.py models/common.py
# Pillow >= 10 removed font.getsize (only used to draw labels)
sed -i -E 's/w, h = self\.font\.getsize\((label|text)\)/w, h = self.font.getbbox(\1)[2:4]/' utils/plots.py
# numpy >= 2.4 removed np.trapz (same function, new name)
grep -q trapezoid utils/metrics.py || sed -i -E 's/np\.trapz\(/getattr(np, "trapezoid", getattr(np, "trapz", None))(/' utils/metrics.py
# v6.2 stops NMS after 0.3 s + 0.03 s per image and returns the remaining images of the batch WITHOUT any box: on a busy
# computer this silently lowers recall and mAP
sed -i -E 's/time_limit = 0\.3 \+ 0\.03 \* bs/time_limit = 60/' utils/general.py
# this old protobuf pin makes YOLOv5 try to downgrade protobuf at every start
sed -i -E 's/^protobuf.*$//' requirements.txt
echo "YOLOv5 ready"
