"""Pre-process / inference / post-process time per image, measured the same way for every model.

Batch 1, FP16, conf 0.25, NMS IoU 0.45, the 99 val images already in memory. All models are loaded together and take turns on
every image, so a slow moment of the computer hits all of them. 20 warm-up images, 3 passes, median.
GPU work is synchronised before each clock reading.
Usage: speed.py <run> <run> ...
"""
import sys, time
import cv2
import numpy as np
import torch
from common import WORK, images
from experiments import BASE, EXP, is_v5

sys.path.insert(0, str(WORK / "yolov5"))
from models.common import DetectMultiBackend
from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_coords
from ultralytics import YOLO

DEV = torch.device("cuda:0")


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def v5(weights, imgsz):
    model = DetectMultiBackend(weights, device=DEV, fp16=True)

    @torch.no_grad()
    def step(im0):
        t0 = clock()
        im = letterbox(im0, imgsz, stride=32, auto=True)[0].transpose(2, 0, 1)[::-1]
        im = torch.from_numpy(np.ascontiguousarray(im)).to(DEV).half()[None] / 255
        t1 = clock()
        y = model(im)
        t2 = clock()
        d = non_max_suppression(y, 0.25, 0.45, max_det=300)[0]
        d[:, :4] = scale_coords(im.shape[2:], d[:, :4], im0.shape)
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (clock() - t2) * 1e3
    return step


def ultra(weights, imgsz, kw):
    model = YOLO(weights)

    def step(im0):                                   # Ultralytics synchronises its own timers
        s = model.predict(im0, imgsz=imgsz, conf=0.25, iou=0.45, half=True, verbose=False, **kw)[0].speed
        return s["preprocess"], s["inference"], s["postprocess"]
    return step


step = {}
for r in sys.argv[1:]:
    c = {**BASE, **EXP[r]}
    w = WORK / f"runs/train/{c.get('use', r)}/weights/best.pt"
    step[r] = v5(w, c["img"]) if is_v5(c) else ultra(w, c["img"], dict(nms=False) if "extra" in c else {})
ims = [cv2.imread(str(f)) for f in images("val")]
T = {r: [] for r in step}
for im in ims[:20] + ims * 3:
    for r in step:
        T[r].append(step[r](im))
for r in step:
    t = np.array(T[r][20:])
    m, n = np.median(t, axis=0), len(ims)
    p = [np.median(t[i*n:(i+1)*n, 1]) for i in range(3)]
    print(f"{r:12s} {m[0]:.2f}ms pre-process, {m[1]:.2f}ms inference, {m[2]:.2f}ms post-process   (inference in each pass: {p[0]:.2f} {p[1]:.2f} {p[2]:.2f})")
