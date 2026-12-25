# YOLO Bonus Challenge – Mask detection

<p class="author"><b>Nizar El Andaloussi Benbrahim</b></p>

<p class="cap">Classes: <b>none</b> = half-worn mask, <b>bad</b> = no mask, <b>good</b> = mask. Unless stated otherwise: YOLOv5 v6.2, 640 px, 30 epochs, batch 16, seed 0, RTX 3070 Laptop (8 GB), torch 2.5.1. P, R and mAP come from <code>val.py</code>.</p>

**Data.** The dataset was rebuilt from a public copy of the Lab images and annotations [3]. Files without a match and 12 duplicate photos were removed (some duplicates would have been in both train and test). 662 images are left; the Lab slides announce 682, so small differences with the Lab are expected.

## Task A – Re-split and evaluate

**Method.** The images are shuffled (seed 42) and split 70/15/15: 463 train, 99 val, 100 test. YOLOv5s starts from `yolov5s.pt`. `best.pt` is chosen on val, then the test set is used once. To compare with the Lab, I also trained on the Lab split (first 80% = train, last 20% = both val and test, no shuffle).

| Run | Classes | P | R | mAP@0.5 | mAP@0.5:0.95 | AP50 none / bad / good |
|---|---|---|---|---|---|---|
| Lab split, YOLOv5m, no pretraining (val = test) | all | 0.866 | 0.443 | 0.527 | 0.295 | 0.099 / 0.583 / 0.900 |
| Lab split, YOLOv5m, pretrained (val = test) | all | 0.570 | 0.669 | 0.683 | 0.479 | 0.162 / 0.913 / 0.975 |
| Lab split, YOLOv5s, pretrained (val = test) | all | 0.580 | 0.694 | 0.678 | 0.452 | 0.174 / 0.890 / 0.972 |
| My split, YOLOv5s, **val** | all | 0.661 | 0.688 | 0.692 | 0.456 | 0.268 / 0.852 / 0.957 |
| **My split, YOLOv5s, test** | **all** | **0.531** | **0.656** | **0.659** | **0.427** | 0.114 / 0.898 / 0.967 |
| – test, per class | none (12 faces) | 0.082 | 0.090 | 0.114 | 0.080 | |
| | bad (123 faces) | 0.734 | 0.899 | 0.898 | 0.508 | |
| | good (411 faces) | 0.777 | 0.978 | 0.967 | 0.694 | |

<div class="row" style="width:84%;margin:auto"><img src="../results/runs/baseline/confusion_matrix.png"><img src="../results/runs/baseline/PR_curve.png"></div>
<p class="cap">Baseline on the test set. Left: confusion matrix at conf 0.25 (columns = true class; of the 12 <b>none</b> faces, 67% are called good and 33% bad). Right: PR curve.</p>

**How far is the test mAP from the Lab's val mAP, and why?** The Lab slides show a val mAP@0.5 of 0.50 to 0.51 after 30 epochs. I get 0.527 when I repeat that setup without pretrained weights. My test mAP is 0.659, so about 0.13 higher, but this comes from the COCO weights and not from a better evaluation. With the same model and the same weights, the Lab split gives 0.678 and my test set 0.659: the honest score is 0.02 lower. The whole gap comes from `none` (0.174 → 0.114); `bad` and `good` move by less than 0.01. A gap of 0.02 is also what I get by only changing the random seed (last section), so it is small. The order of the files is not a problem here: both parts of the Lab split have the same face sizes and nearly the same class shares.

**A hidden problem of the shuffle.** The dataset contains several shots or crops of the same scene. By matching key points between images, I found 12 test images that share a scene with train or val, and they hold 5 of the 12 `none` faces. Without them (88 images) the baseline drops from 0.659 to 0.640. A split by scene would be cleaner than a random one.

**Why is it wrong to pick the best model with the test set?** The test set must play the role of images the model has never met. If it chooses the epoch (or the model, or `--conf`), the score keeps the luckiest fit to these images, and no independent data is left to measure the real performance. The Lab does this: `val` and `test` are the same file, so `best.pt` is the epoch that scores best on the test images. In my Lab-split run the chosen epoch has mAP@0.5 = 0.678 while the mean of the last 10 epochs is 0.665. Part of this is normal progress, so the bias is at most about 0.01 here, but it grows with the number of models compared.

## Task B – Class balance and errors

<img src="../results/figures/class_balance.png" style="width:68%">

**Counts and scores.** In train there are 88 `none`, 435 `bad` and 2080 `good` faces (3%, 17%, 80%). Test AP@0.5 follows the same order: 0.114, 0.898, 0.967. But the relation is not linear: `bad` has 5 times fewer faces than `good` and loses only 0.07, while `none` has 5 times fewer than `bad` and loses 0.78. Quantity alone does not explain it.

**Error review.** At conf 0.25 and IoU 0.5 the baseline makes 127 errors on the test set. All of them were cropped and sorted by cause (`results/error_causes.csv`); 16 are shown below.

<img src="../results/figures/errors.png" style="width:60%">
<p class="cap">Thick box = label, thin box = prediction. Green = good, red = bad, orange = none. Third line: face size at 640 px and image number.</p>

| Error | Count | Causes |
|---|---|---|
| Miss | 30 | occlusion or cut face 10, side view 9, small or blurred 9, unusual mask 1, dark image 1 |
| Wrong class | 18 | half-worn vs worn / no mask 12, small or blurred 2, object that looks like a mask 2, unusual mask 1, dark image 1 |
| Extra box | 79 | real face that nobody labelled 42, second box on a labelled face 35, background 2 |

Two things stand out. First, all 12 `none` faces of the test set are found, but all 12 get the wrong class: the problem is the classification, not the detection. Second, about half of the extra boxes (42 of 79) are real faces missing from the labels, so the true precision is better than the reported one.

**First fix: oversampling.** Each training image that contains a `none` face is listed 4 times in `train.txt` (`none` 88 → 352 faces, 463 → 670 images per epoch). Val and test do not change.

| Test AP@0.5 | all | none | bad | good | mAP@0.5:0.95 | Training |
|---|---|---|---|---|---|---|
| Baseline | 0.659 | 0.114 | 0.898 | 0.967 | 0.427 | 3.4 min |
| Fix 1: oversampling ×4 | 0.665 | 0.145 | 0.887 | 0.965 | 0.432 | 4.1 min |
| Fix 2: class loss ×10 | 0.748 | 0.452 | 0.832 | 0.961 | 0.440 | 4.4 min |

| Mean of 3 seeds | all | none | bad | good |
|---|---|---|---|---|
| Baseline | 0.669 ± 0.019 | 0.147 ± 0.061 | 0.894 ± 0.005 | 0.966 ± 0.002 |
| Oversampling ×4 | 0.664 ± 0.013 | 0.135 ± 0.033 | 0.891 ± 0.005 | 0.966 ± 0.003 |

**Second fix: class loss ×10.** The errors are class errors, and YOLOv5 multiplies its class-loss gain by `nc/80`: with 3 classes it falls from 0.5 to 0.019. The model is hardly punished for a wrong class. I set `cls: 5.0` instead of 0.5 in a copy of `hyp.scratch-low.yaml` (one value, not tuned).

**Changing `--conf` (no training).** <img src="../results/figures/conf_tradeoff.png" style="width:86%">
At 0.05 the baseline finds 7 of the 12 `none` faces, but only 7% of its `none` boxes are right. At the default 0.25 it finds none of them. For the other classes 0.25 to 0.4 is a good range.

**Which class is the hardest?** `none`, for both reasons. There is little data (88 training faces, and only 12 in test, so one face is worth 8 points of recall). It is also hard to tell apart: the only difference with `good` is a few pixels around the nose, and in the Lab's labels `none` also covers masks under the chin that look like `bad`. The median face is 36 px wide at 640, so the nose is only a few pixels.

**Did the fix work, and what did it cost?** Oversampling did not work. With one seed it looks slightly better (0.114 → 0.145), but over 3 seeds there is no gain (0.147 → 0.135). Copies of the same 88 faces bring no new information, and the class loss stays tiny. It costs 45% more images per epoch and 0.7 min. The larger class loss did work: `none` goes from 0.114 to 0.452 (val: 0.268 → 0.577), and 5 of the 12 faces are right at conf 0.25 instead of 0. The price is on `bad`: 0.898 → 0.832. It was run with one seed, but the gain is much larger than the seed noise.

## Task C – Ablation study

**Method.** Each run changes one setting of the Task A baseline. `best.pt` is chosen on val and tested once. Time is measured after all trainings, alone on the GPU: batch 1, FP16, conf 0.25, median over the 99 val images, all models taking turns on each image.

| Setting | mAP@0.5 | mAP@0.5:0.95 | AP50 none / bad / good | Training (min) | Inference (ms) | Pre + inf. + NMS (ms) |
|---|---|---|---|---|---|---|
| **Baseline** (v5s, 640, 30 ep., pretrained) | 0.659 | 0.427 | 0.11 / 0.90 / 0.97 | 3.4 | 10.8 | 15.0 |
| Model: YOLOv5n | 0.604 | 0.360 | 0.05 / 0.82 / 0.94 | 2.8 | 11.4 | 15.4 |
| Model: YOLOv5m | 0.686 | 0.465 | 0.15 / 0.93 / 0.98 | 5.9 | 14.2 | 18.2 |
| Image size: 416 | 0.635 | 0.372 | 0.13 / 0.83 / 0.95 | 2.9 | 11.0 | 14.4 |
| Image size: 832 | 0.711 | 0.483 | 0.25 / 0.91 / 0.98 | 5.4 | 11.5 | 16.2 |
| From scratch | 0.493 | 0.254 | 0.06 / 0.54 / 0.88 | 4.6 | 10.6 | 14.5 |
| **Epochs: 100** | **0.827** | **0.541** | 0.62 / 0.89 / 0.97 | 13.3 | 10.8 | 14.8 |
| Data: 50% of train | 0.618 | 0.371 | 0.08 / 0.83 / 0.94 | 2.6 | 11.1 | 15.1 |
| Data: 25% of train | 0.521 | 0.262 | 0.04 / 0.63 / 0.89 | 1.7 | 10.6 | 14.5 |
<p class="cap">Test set (100 images). Training time: RTX 3070 Laptop, batch 16. The "from scratch" and 832 px runs used 4 data-loading processes instead of 8 (memory limit), so their training time is not strictly comparable.</p>

<img src="../results/figures/ablation_curves.png">
<p class="cap">Loss (top) and mAP@0.5 (bottom) per epoch on val, from <code>results.csv</code>. Blue = baseline in every column. The 100-epoch run is in the overfitting figure below.</p>

**What matters most?** The number of epochs (+0.17), and almost all of it comes from `none` (0.11 → 0.62): finding faces is learned in about 15 epochs, telling a half-worn mask from a worn one takes much longer. Then come pretraining and the amount of data. Going from 50% to 100% of the images still adds 0.04, so more photos would probably still help. A bigger model or bigger images help less (+0.03 and +0.05), because most faces are already found.

**Which setting for a live camera at the school gate?** YOLOv5s at 640 px trained for 100 epochs. On val, which is the right set for this choice, it is far ahead (0.893 against 0.712 for the next one, 832 px). The extra epochs cost 10 minutes once and nothing at the gate: 15 ms per image, about 65 images/s, when a camera sends 25 to 30. YOLOv5n is not faster here, because at batch 1 this GPU spends its time launching the layers, and v5n and v5s have the same 213 layers. On a small board without a GPU the computation would count (4.1 GFLOPs against 15.8) and v5n would have to be measured again. Before using it at a real gate, I would add photos from that gate (see Task D).

**How much does pretraining help?** A lot: 0.659 against 0.493 in mAP@0.5 and 0.427 against 0.254 in mAP@0.5:0.95, for the same number of epochs. The pretrained model passes 0.4 val mAP at epoch 8, the other one at epoch 21. `bad` suffers most (0.90 → 0.54): these faces are few and small. COCO has no mask class, so what is transferred is general: edges, textures, shapes of heads and people. With only 463 images there is not enough data to learn this again, so the fine-tuning only has to learn the mask.

**Any overfitting?**
<img src="../results/figures/overfitting.png">
Yes, a little, in the 100-epoch run. The curve that shows it is the **val objectness loss**: it is lowest at epoch 53 (0.026), then rises to 0.030 while the train loss keeps falling. The val class loss does the same after epoch 76. The val mAP does not fall, it only stops growing after about epoch 60, so the overfitting is mild. Choosing `best.pt` on val (epoch 76) limits the damage. The 30-epoch runs show no overfitting: their val loss is still at its lowest in the last epochs, so they are rather under-trained.

## Task D – My own photos

### D-1 My photos

**Method.** 30 photos of me (2021 to 2026): indoor, outdoor, night, backlight, side views, glasses, one cloth mask. The boxes were placed by an AI assistant (Claude) on the enlarged images, not by me in LabelImg, in YOLO format with the class order of `data.yaml`. They include the recognisable passers-by. This gives 42 faces: 39 `bad`, 2 `good`, 1 `none`. **Limit:** I wear a mask in only one photo, so this set really measures one class, `bad`. Photos of the same moment look alike, so I split by session and not at random: 20 photos for training, 10 held out (10 faces, all `bad`). I continue from the baseline `best.pt` for 15 epochs on train + 20 photos. The *control* does the same 15 epochs without the new photos, to separate the effect of the photos from the effect of training longer.

| Model | Tested on | AP50 bad | AP50-95 bad | Faces right at conf 0.25 | mAP@0.5, Lab test set |
|---|---|---|---|---|---|
| Baseline (zero-shot) | all 30 photos | 0.821 | 0.348 | 27 / 42 | |
| Baseline (before) | 10 held-out photos | 0.914 | 0.381 | 8 / 10 | 0.659 |
| **+ 20 photos** | 10 held-out photos | **0.995 ± 0.000** | **0.643 ± 0.052** | 10, 10, 10 / 10 | **0.722 ± 0.003** |
| Control | 10 held-out photos | 0.975 ± 0.018 | 0.377 ± 0.043 | 7, 7, 6 / 10 | 0.688 ± 0.012 |

<p class="cap">± = standard deviation over 3 seeds. Zero-shot on all 30 photos, mean of the 3 classes: P = 0.362, R = 0.391, mAP@0.5 = 0.309, mAP@0.5:0.95 = 0.123; it says little, because <b>none</b> (AP50 0.034) and <b>good</b> (0.071) have only 1 and 2 faces.</p>

<img src="../results/figures/task_d_own.png">
<p class="cap">Zero-shot errors on my photos (conf 0.25). Thick box = label, thin box = prediction. Green = good, red = bad, orange = none.</p>

**What breaks the model?** Two things. Small passers-by: only 5 of the 14 are right. And very large faces: in a selfie my face is about 166 px at 640, against 36 px for the median Lab face. The image size shows it: of the 28 large faces, 26 are right at `--img 320`, 22 at 640, 8 at 960 and only 1 at 1280. The model has learned the face sizes of news photos. The one masked photo (nose out) is called `good`, the same mistake as in Task B.

**Did 20 photos help?** Yes: 10 of 10 faces instead of 8, while the control gets 6 or 7. The two side views that were missed are now found. The boxes also fit better (AP50-95 0.38 → 0.64), partly because the model learns the box style of these labels. But it is always my face, in training and in test, so this does not prove a gain on other people. The old test set did not get worse (0.722, control 0.688).

### D-2 Public photos with masks

**Method.** My photos cannot test the mask classes, so I repeated the experiment on 36 photos that I did not shoot: MAFA images [1] with the human labels of FMLD [2] (incorrectly masked → `none`, unmasked → `bad`, masked → `good`). They were chosen by scene before running any model, and have no scene in common with the Lab data. 86 faces: 19 `none`, 20 `bad`, 47 `good`. 20 photos drawn at random (seed 42) for training, 16 held out; same training and same control.

| Model | Tested on | mAP@0.5 | mAP@0.5:0.95 | AP50 none | AP50 bad | AP50 good | Faces right at conf 0.25 |
|---|---|---|---|---|---|---|---|
| Baseline (zero-shot) | all 36 photos | 0.697 | 0.331 | 0.533 | 0.753 | 0.805 | 59 / 86 |
| Baseline (before) | 16 held-out photos | 0.725 | 0.359 | 0.597 | 0.740 | 0.838 | 33 / 46 |
| **+ 20 photos** | 16 held-out photos | **0.769 ± 0.014** | 0.388 ± 0.006 | 0.696 ± 0.064 | 0.762 ± 0.036 | 0.851 ± 0.028 | 38, 39, 36 / 46 |
| Control | 16 held-out photos | 0.725 ± 0.012 | 0.356 ± 0.022 | 0.590 ± 0.071 | 0.741 ± 0.075 | 0.845 ± 0.034 | 34, 35, 36 / 46 |
| Baseline (before) | Lab test set | 0.659 | 0.427 | 0.114 | 0.898 | 0.967 | |
| **+ 20 photos** | Lab test set | **0.708 ± 0.013** | 0.460 ± 0.006 | 0.245 ± 0.031 | 0.906 ± 0.011 | 0.973 ± 0.004 | |
| Control | Lab test set | 0.688 ± 0.012 | 0.440 ± 0.006 | 0.204 ± 0.048 | 0.893 ± 0.016 | 0.966 ± 0.003 | |
<p class="cap">± = standard deviation over 3 seeds of the fine-tuning. P and R of every run are in the notebook. Zero-shot on all 36 photos: P = 0.650, R = 0.667.</p>

<img src="../results/figures/task_d.png" style="width:88%">
<p class="cap">Zero-shot errors on the public photos, same colours.</p>

**Is there a domain shift?** Yes, for the two common classes: AP@0.5 falls from 0.898 to 0.753 for `bad` and from 0.967 to 0.805 for `good`. mAP@0.5:0.95 also falls (0.427 → 0.331), partly because FMLD draws wider boxes than the Lab (visible in the figure). The overall mAP@0.5 hides this, because `none` scores higher here: it is 22% of the faces instead of 2%, and these faces are larger (median 119 px against 61 px in the Lab test set). Its AP comes from low-confidence boxes: at conf 0.05 the baseline finds 14 of the 19 `none` faces, at 0.25 only 2.

**Which scenes broke the model most?** Faces with the right class, zero-shot at conf 0.25: side 1/6, glasses 2/5, cloth 3/6, night 8/13, plain 2/3, crowd 30/37, backlight 13/16. Side views are the worst, but the main cause is the class: 17 of the 27 errors are `none` faces (only 2 of 19 are right). The model mostly answers "there is a mask, so it is `good`".

**Did 20 photos help? Did the old test set get worse?** Yes, a little: on the held-out photos 0.725 → 0.769, while the control stays at 0.725. Most of the gain is on `none` (0.597 → 0.696), because the 20 photos bring 12 half-worn masks. The old test set even improved (0.659 → 0.708), but the control explains more than half of this (0.688). Side views are still wrong (0 or 1 of 2). With 46 faces, this shows a direction rather than an exact gain.

**What does this teach about data diversity?** What counts is what the new photos contain. Mine bring large faces and side views, and exactly these get fixed; the public ones bring half-worn masks, and `none` improves. 20 targeted images give about as much as going from 50% to 100% of the Lab images (+232 images, Task C). What is absent does not improve by itself, and only a test on photos from the target place shows it: the Lab test set alone gives 0.967 for `good` and would never have shown the drop to 0.805.

## Task E – Newer YOLO versions

### E-1 Experiments

**Method.** YOLOv8s, YOLO11s and YOLO26s are trained with the `ultralytics` 8.4.250 package on the same `data_split.yaml`: 30 epochs, 640 px, batch 16, pretrained on COCO. The other settings are the defaults of each version. YOLO26s is tested twice with the same weights: with its default head + NMS, and with its NMS-free head.

| Model | Params (M) | GFLOPs | AP50 none | AP50 bad | AP50 good | mAP@0.5 | mAP@0.5:0.95 | Pre / infer / post (ms) |
|---|---|---|---|---|---|---|---|---|
| YOLOv5s | 7.02 | 15.8 | 0.114 | 0.898 | 0.967 | 0.659 | 0.427 | 1.9 / 10.8 / 2.4 |
| YOLOv8s | 11.13 | 28.4 | 0.810 | 0.934 | 0.968 | **0.904** | **0.654** | 1.4 / 12.2 / 1.9 |
| YOLO11s | 9.41 | 21.3 | 0.700 | 0.937 | 0.971 | 0.869 | 0.636 | 1.3 / 16.4 / 1.8 |
| YOLO26s (NMS) | 9.47 | 20.5 | 0.688 | 0.942 | 0.973 | 0.868 | 0.617 | 1.3 / 18.5 / 1.8 |
| YOLO26s (NMS-free) | 9.47 | 20.5 | 0.713 | 0.934 | 0.970 | 0.873 | 0.607 | 1.3 / 18.7 / 0.7 |
<p class="cap">Test set. Parameters and GFLOPs of the fused 3-class model at 640 px. Time: same method as Task C.</p>

**Why is YOLOv5 so far behind?** For `good` all versions are equal, and for `bad` the gap is 0.04. The difference is `none` (0.11 against 0.69 to 0.81). Two controls were run to find the cause:

| Test set: 100 images → 88 without shared scenes | mAP@0.5 | AP50 none |
|---|---|---|
| YOLOv5s, 30 epochs | 0.659 → 0.640 | 0.114 → 0.048 |
| YOLOv5s, class loss ×10 | 0.748 → 0.672 | 0.452 → 0.233 |
| YOLOv5s, 100 epochs | 0.827 → 0.770 | 0.617 → 0.445 |
| YOLOv8s trained with SGD, like YOLOv5 | 0.843 → 0.731 | 0.662 → 0.332 |
| YOLOv8s (default: AdamW) | 0.904 → 0.872 | 0.810 → 0.718 |
| YOLO11s | 0.869 → 0.810 | 0.700 → 0.526 |
| YOLO26s | 0.868 → 0.768 | 0.688 → 0.390 |

Part of the gap is the tiny class loss of YOLOv5 with 3 classes (Task B): a larger class loss closes some of it, and 100 epochs close most of it on the full test set. The newer versions do not reduce their class loss when there are few classes. The optimizer also plays a part, but YOLOv8s with SGD stays far above YOLOv5s. The second number shows that part of the `none` score is memory of scenes seen in training. Only 7 `none` faces are left there, so it gives a direction, not a precise value. The order "YOLOv5s last, YOLOv8s first" does not change.

### E-2 Architecture

| Aspect | YOLOv5 (v6.2) | YOLOv8 | YOLO11 | YOLO26 |
|---|---|---|---|---|
| Anchors | 9 preset box shapes, 3 per scale; AutoAnchor checks that they fit the data | None: each grid point predicts its distance to the 4 sides of the box | None, same as v8 | None, same as v8 |
| Backbone / neck | CSP backbone with C3 blocks, SPPF; FPN + PAN neck, also C3 | Same layout, C3 replaced by C2f (every bottleneck output is kept and concatenated) | C2f replaced by the lighter C3k2; a C2PSA self-attention block after SPPF | Like YOLO11, with a residual link in SPPF and attention also in the last neck block |
| Detection head | Coupled: one 1×1 conv gives box, objectness and classes for each anchor | Decoupled: separate box and class branches, no objectness; each side predicted as a 16-bin distribution | Like v8, with depthwise convs in the class branch (cheaper) | Two copies of the head: one-to-many and one-to-one; sides predicted directly, no bins |
| Box loss | CIoU (plus BCE for objectness and class) | CIoU + DFL | CIoU + DFL | CIoU + L1, DFL removed; "Progressive Loss" moves the weight from the one-to-many head (0.8 → 0.1) to the one-to-one head |
| Label assignment | Fixed rule: an anchor is positive if its width and height are within ×4 of the object; 2 neighbour cells are added | Task-aligned: the 10 points with the best mix of class score and IoU | Same as v8 | Same for one-to-many; a single point per object for one-to-one. STAL enlarges tiny boxes so that they always get a positive point |
| Needs NMS? | Yes | Yes | Yes | Not with the one-to-one head (`nms=False`). The current package still uses the other head + NMS by default |
| Interface | A repo to clone: `train.py`, `val.py`, `detect.py` | `ultralytics` package: `YOLO("yolov8s.pt").train(...)` or `yolo` command | Same package, only the weight name changes | Same package |

<p class="cap">Sources: YOLOv5 v6.2 code (models/yolov5s.yaml, models/yolo.py, utils/loss.py), github.com/ultralytics/yolov5; Ultralytics docs, docs.ultralytics.com/models/ (yolov5, yolov8, yolo11, yolo26); Jocher et al., <i>Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models</i>, arXiv:2606.03748 (2026); ultralytics 8.4.250 code (cfg/models, nn/modules/head.py, utils/loss.py, utils/tal.py). In this package version the STAL box enlargement is in the assigner shared by all models, so v8 and 11 trained here get it too.</p>

**Is the Focus layer still in v6.2?** No. The first line of the backbone in `models/yolov5s.yaml` is `[-1, 1, Conv, [64, 6, 2, 2]]`: a normal 6×6 convolution with stride 2. It sees the same 2×2 pixel groups as Focus (slice the image into 4, then 3×3 conv) and does an equivalent computation, but it is a standard operation, so it is easier to export.

**Does anchor-free help with small or crowded faces?** Not clearly here. Faces of the test set found at conf 0.25 (IoU ≥ 0.5):

| Faces | Total | YOLOv5s | YOLOv5s, 100 ep. | YOLOv8s | YOLO11s | YOLO26s |
|---|---|---|---|---|---|---|
| < 16 px, right class | 45 | 27 | 31 | 32 | 27 | 33 |
| < 16 px, any class | 45 | 30 | 34 | 34 | 32 | 35 |
| images with 10+ faces, right class | 254 | 229 | 235 | 235 | 237 | 236 |
| images with 10+ faces, any class | 254 | 236 | 239 | 238 | 240 | 239 |

The anchor-free models find 2 to 5 more small faces than the 30-epoch YOLOv5s. But YOLOv5s trained for 100 epochs, still with anchors, reaches the same level, so the gap comes from training rather than from the anchors. This is plausible: AutoAnchor had already checked that the preset boxes fit these faces, so anchors were not the weak point. With only 45 small faces, a gap of 2 or 3 is noise.

**YOLO26 drops NMS. Why does it help deployment, and did the postprocess time change?** NMS is a loop outside the network: it compares boxes two by two, its time depends on the number of faces, it needs thresholds to tune, and it often has to be rewritten for each target (ONNX, TensorRT, phone chip). Without it, the exported network directly gives the final boxes, in a more constant time. With the same weights, postprocess goes from 1.8 to 0.7 ms. The total hardly changes on this GPU (21.6 → 20.7 ms) because inference dominates. The accuracy is close (0.868 → 0.873 and 0.617 → 0.607), but at conf 0.25 the NMS-free head finds fewer faces in crowded images (230 against 239 of 254).

**Is the newest version always the best here?** No. On test YOLOv8s is first (0.904), then YOLO26s and YOLO11s (0.87). YOLOv8s is also the fastest of the three. But on val the order is the opposite (YOLO26s 0.883, YOLO11s 0.870, YOLOv8s 0.859), so I cannot really separate them: the gap comes from `none`, where one face is worth 8 points of recall, and each was trained once. The newer designs are tuned on COCO (80 classes, 118,000 images). Here `good` is already at 0.97 for everyone, and what limits the score is the few and ambiguous `none` labels, which a new architecture does not fix. The only safe conclusion is that all three beat YOLOv5s with default settings.

## Noise and reproducibility

The baseline was trained with 3 seeds: test mAP@0.5 = 0.659, 0.691, 0.656 (mean 0.669, standard deviation 0.019); for `none` alone 0.114, 0.218, 0.110. Oversampling and Task D also have 3 seeds. The other settings were run once, so differences below about 0.04 in mAP, or 0.12 in `none` AP, should not be read as real. One bug was found on the way: v6.2 stops NMS after a time limit and returns the remaining images of the batch without any box, which lowered two test scores when the computer was busy. I removed the limit and ran these tests again. Code, splits and logs: `github.com/Kingwizar/yolo-mask-bonus`.

## References

[1] MAFA: S. Ge et al., *Detecting Masked Faces in the Wild with LLE-CNNs*, CVPR 2017. [2] FMLD labels: B. Batagelj et al., *How to Correctly Detect Face-Masks for COVID-19 from Visual Information?*, Applied Sciences, 2021, github.com/borutb-fri/FMLD. [3] Lab images: github.com/5starkarma/no-mask; annotations: github.com/huangjuite/dl_class. Sources for Task E-2 are below its table.

## Use of generative AI

I used generative AI (Claude) for this assignment. It mainly generated the code: data preparation, training and evaluation scripts, figures and notebook. It was also used to run the experiments, to sort the test errors by cause, to draw the boxes of my photos (Task D-1) and to draft this report. All numbers come from the training runs in the notebook.
