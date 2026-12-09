# 🐱 Cat Detector

Teach your PC to tell your cats apart from photos, then watch it name them live on your webcam.
Everything runs locally. No GPU or cloud needed.

## How it works

1. **Find the cats.** YOLO11 is pretrained to detect "cat", so it puts a box around every cat in the frame.
2. **Fingerprint each cat.** A pretrained image network turns each cat crop into a vector of numbers.
3. **Compare.** Each new cat is compared with the fingerprints from your photos, and the closest match wins.

Because step 3 is only a comparison, "training" takes seconds and works with 15 to 30 photos per cat.
For the full explanation, see [How recognition works](#how-recognition-works) and [How YOLO works](#how-yolo-works) below.

## Setup (once)

You need **Python 3.10 to 3.12** from [python.org](https://www.python.org/downloads/). On Windows, tick **"Add python.exe to PATH"** during install.

| | Windows | Mac / Linux |
|---|---|---|
| Install | double-click `setup_windows.bat` | `./setup_mac_linux.sh` |
| Training app | double-click `start_app.bat` | `./start_app.sh` |
| Live webcam only | double-click `start_live.bat` | `./start_live.sh` |

The first run downloads two small model files (about 20 MB in total) into `weights/`.

## Using it

The app opens in your browser at http://127.0.0.1:7860.

1. **Add photos.** Type a cat's name, drop in photos of that cat, and press **Save**. Repeat for the second cat.
2. **My cats.** Review the photos, remove bad ones, or rename or delete a cat.
3. **Train.** Press the button. You get a self-test accuracy score and a gallery of the cat crops the model learned from.
4. **Test & Live.** Try a single photo or webcam snapshot, or press **Open live webcam window**.

Live window keys: **Q** quits, **S** saves a snapshot to `snapshots/`, and **+ / −** makes it stricter or looser.

Labels you'll see:
- **Cat name + %** means it is that cat, with this much confidence among your cats.
- **Not sure** means it looks like a mix of your cats. Lower the confidence slider if this happens too often.
- **Unknown** means the cat doesn't look like any of yours (a neighbour's cat, for example).

## Tips for good accuracy

- Use **15 to 30 photos per cat**, varied: different angles, sitting and lying, different rooms, daylight and lamp light.
- Include some photos **taken with the webcam itself**. Use the webcam snapshot on tab 4, save it with your phone or the **S** key, then add it in tab 1.
- Each photo should show only **that one cat**. If both cats are in a photo, the biggest one is used.
- If one of your own cats keeps showing as **Unknown**, raise `UNKNOWN_MARGIN` in `core.py`, for example to `0.08`.
- If your two cats look very similar (same colour), use more photos and try `EMBEDDER_WEIGHTS = "yolo11m-cls.pt"` in `core.py`.

## How recognition works

The app recognises each cat with two pretrained neural networks and a small amount of maths. The networks do the seeing: one finds cats in the frame, the other turns each cat into a fingerprint. The maths does the remembering: it compares that fingerprint with fingerprints saved from your photos.

Neither network was trained on your cats; Ultralytics trained both on millions of images. Pressing **Train** only saves fingerprints of your photos, which is why it takes seconds.

```mermaid
flowchart LR
    F["Frame<br/>webcam image"] --> D["Find cats<br/>YOLO11n"]
    D --> E["Fingerprint<br/>YOLO11s-cls"]
    E --> C["Compare<br/>top-3 similarity"]
    C --> X["Decide<br/>name / not sure / unknown"]
    P["Your photos<br/>fingerprints saved at Train"] --> C
    classDef nn fill:#E6F1FB,stroke:#378ADD,color:#0C447C
    classDef maths fill:#FAECE7,stroke:#D85A30,color:#712B13
    class D,E nn
    class C,X,P maths
```

Blue = pretrained neural network. Orange = simple maths on your own cats.

For the full algorithm, with formulas, pseudocode, a worked numeric example and a tuning guide, see [ALGORITHM.md](ALGORITHM.md).

### Step 1: YOLO11n finds the cats

YOLO ("You Only Look Once") scans the whole frame in a single pass and returns boxes around every cat. It splits the image into a grid, and each grid cell guesses boxes with a confidence score and one of 80 classes (cat, dog, person and so on). One cat usually gets several overlapping guesses, so two cleanup rules run next:

1. **Confidence threshold:** guesses below 0.35 are dropped (`DETECT_CONFIDENCE` in `core.py`).
2. **Non-max suppression (NMS):** among guesses that overlap the same object, only the highest-scoring box is kept.

Example: two cats in a room. Eight raw guesses become two boxes, one per cat.

| Guess | Class | Confidence | Result at 0.35 with NMS |
|---|---|---|---|
| Lying cat, box A | cat | 0.91 | Kept |
| Lying cat, box B | cat | 0.84 | Removed by NMS (overlaps A) |
| Lying cat, box C | cat | 0.62 | Removed by NMS (overlaps A) |
| Sitting cat, box A | cat | 0.78 | Kept |
| Sitting cat, box B | cat | 0.55 | Removed by NMS |
| Sitting cat, box C | dog | 0.41 | Removed by NMS |
| Lamp | cat | 0.22 | Below threshold |
| Cushion | cat | 0.12 | Below threshold |

Cats are sometimes guessed as dogs, as in the sitting cat's third box. That's why `core.py` accepts both cat and dog boxes and then removes duplicates that overlap by more than 60%.

### Step 2: YOLO11s-cls turns each cat into a fingerprint

Each detected box is cut out and passed through a convolutional neural network (CNN), which reduces the cat to one list of numbers called an embedding: a fingerprint for how this cat looks. Each stage makes the image smaller but describes it in more depth:

1. **Early layers** react to edges and fur lines.
2. **Middle layers** react to stripes, patches and textures.
3. **Deep layers** react to whole parts: ears, eyes, face shape.
4. **Pooling** squeezes the last stage into a single vector, the fingerprint.

The network was originally trained to name 1,000 kinds of objects. The app throws away that final naming layer and keeps only the fingerprint.

- Every fingerprint is scaled to length 1, so only its direction matters when two are compared.
- During training, each photo is fingerprinted twice, once as-is and once mirrored, which doubles the examples for free.

### Steps 3 and 4: compare and decide

The app names a cat with **k-nearest neighbours**: a new fingerprint belongs to the cat whose saved fingerprints it sits closest to. Think of each cat's photos as a cluster of points on a map.

1. **Similarity.** The new fingerprint is compared with every saved one using cosine similarity. 1.0 means they point the same way; lower means more different.
2. **Top-3 average.** For each cat, the 3 most similar photos are averaged into that cat's score (`TOP_K`). One odd photo can't swing the result.
3. **Confidence.** A softmax turns the scores into percentages that add up to 100%. The temperature T (`TEMPERATURE`, default 0.02) sets how sharply a small score gap becomes a confident answer: lower T is more decisive.

   $$\text{confidence}_i = \frac{e^{s_i / T}}{\sum_j e^{s_j / T}}$$

4. **Decision.**
   - **Unknown:** the best match is less similar than this cat's own photos usually are to each other. Training learns this floor per cat: the 5th percentile of each photo's top-3 score against the cat's other photos, minus `UNKNOWN_MARGIN` (default 0.05).
   - **Not sure:** confidence is below the minimum (`UNKNOWN_THRESHOLD`, default 0.60).
   - **The cat's name** with its confidence, otherwise.

Three illustrative cases with two cats, Mướp and Gray (floors around 0.92):

| Case | Mướp score | Gray score | Confidence | Label |
|---|---|---|---|---|
| New photo close to Mướp's cluster | 0.98 | 0.72 | Mướp 100% | Mướp 100% |
| Halfway between the two clusters | 0.945 | 0.940 | Mướp 56%, Gray 44% | Not sure |
| A neighbour's cat, far from both | 0.70 | 0.72 | Gray 73% | Unknown (0.72 is below Gray's floor) |

The last row shows why the floor matters: percentages always add up to 100%, even for a cat the app has never seen, so confidence alone can't detect a stranger.

### Live mode: smoothing over 8 frames

In the webcam window, a cat's scores wobble from frame to frame because of lighting, motion blur or a turned head. `live.py` matches each box to the box in the previous frame that it overlaps most (more than 30% counts as the same cat), averages that cat's last 8 score sets, and only then applies the decision rules. The label settles in under a second instead of flickering.

### Why this design suits two cats

- **Few photos needed.** Seeing is borrowed from networks trained on millions of images; your 15 to 30 photos only show where each cat sits among the fingerprints.
- **No network training.** Adding a cat just adds saved fingerprints, so it takes seconds.
- **The trade-off.** The fingerprint network was never taught to tell your two cats apart. If they look very alike, their clusters overlap and more frames come out as Not sure.

When that happens, fine-tune a custom YOLO detector with one class per cat (for example Mướp and Gray), so the network learns exactly the differences that matter. The app's training photos can be turned into that labelled dataset automatically, since the detector already boxes the cat in each one.

## How YOLO works

YOLO ("You Only Look Once") is the detector behind step 1. This section explains what happens inside it.

### The core idea

Older detectors (the R-CNN family, around 2014–2016) worked in two stages: first propose about 2,000 regions that might contain something, then run a classifier on each one. That was accurate but slow.

YOLO turns detection into **one pass of one network**. The image goes in once, and a single output comes out that already holds every box and every class for the whole image. No separate proposal step means real-time speed, which is why it can run on a webcam feed.

### Backbone, neck and head

```mermaid
flowchart LR
    I["Image<br/>640×640"] --> B1["Backbone<br/>160×160"] --> B2["80×80"] --> B3["40×40"] --> B4["20×20"]
    B2 --> N["Neck<br/>FPN + PAN<br/>mix detail + context"]
    B3 --> N
    B4 --> N
    N --> H1["80×80 grid<br/>small cats"]
    N --> H2["40×40 grid<br/>medium cats"]
    N --> H3["20×20 grid<br/>large cats"]
    classDef bb fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef nk fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class B1,B2,B3,B4,H1,H2,H3 bb
    class N nk
```

- **Backbone.** A stack of convolution layers, each halving the image size while adding more feature channels. Early layers see edges and fur. Deeper layers see larger shapes, such as an ear, a face or a curled-up body, but with less precise location. It trades *where* for *what*.
- **Neck.** The deepest map knows *what* but has lost *where*; the shallow maps are the opposite. The neck passes information both ways: deep meaning flows down into the detailed maps (FPN, feature pyramid network), and fine detail flows back up (PAN, path aggregation network). Every scale ends up knowing both.
- **Head.** Predictions are made on three grids. Each cell covers a patch of the image: 8 pixels on the 80×80 grid, 16 on the 40×40 grid and 32 on the 20×20 grid. A cat filling the frame is handled by the coarse grid, a kitten across the room by the fine one.

In total that's 80×80 + 40×40 + 20×20 = **8,400 cells**, and each predicts 4 box edges plus 80 class scores.

### What one grid cell predicts

Every cell answers two questions at once:

1. **"If an object is centred near me, where are its edges?"** It gives four distances from the cell's centre to the box's left, top, right and bottom edges. This is called *anchor-free*: no preset box shapes, just distances.
2. **"What is it?"** It gives one score from 0 to 1 for each of the 80 COCO classes (cat, dog, person, chair…). The highest score becomes the box's confidence.

```
        top
         ↑
 left ←  ●  → right        ● = centre of one grid cell
         ↓                 arrows = predicted distances to the box edges
       bottom
```

Cells on the background give every class a score near 0, so they're filtered out. Several cells inside a cat are confident at the same time, and each proposes nearly the same box. That's normal, and it's why the cleanup step below exists.

### Two details that make the boxes precise

- **Edges as a distribution (DFL).** YOLO11 doesn't output each distance as a single number. For each edge it outputs a probability over 16 possible distances and takes the weighted average. On a fluffy cat whose edge is blurry, the network can say "probably about 6 units, maybe 7", and the average lands between them. This is called Distribution Focal Loss.
- **Scale per grid.** Distances are measured in grid-cell units and then multiplied by the grid's stride (8, 16 or 32 pixels). The same 16 options therefore cover small boxes on the fine grid and big ones on the coarse grid.

### From 8,400 guesses to a few boxes

After one forward pass, YOLO11 has 8,400 candidate boxes. Two filters turn them into the final answer:

1. **Confidence filter:** drop every box whose best class score is below a threshold (`DETECT_CONFIDENCE`, 0.35).
2. **NMS (non-maximum suppression):** sort the remaining boxes by score. Keep the best one, delete any box that overlaps it too much (measured by IoU, intersection over union), and repeat with the next survivor.

The table in [Step 1](#step-1-yolo11n-finds-the-cats) shows eight raw guesses becoming two boxes this way.

### How YOLO learns

This project never retrains YOLO, but training explains its behaviour. For every labelled object in a training image:

1. **Assign responsible cells.** A *task-aligned assigner* picks the cells whose predictions are already both well-placed and confident for that object, typically a handful near its centre. That's why cells near a cat's middle fire hardest.
2. **Score the predictions with three losses**, added together:

   | Loss | Teaches the network… |
   |---|---|
   | CIoU (box) | to make boxes overlap the true box, with the right centre and shape |
   | DFL (edges) | to make each edge's distribution peak at the right distance |
   | BCE (classes) | to give 1 to the right class and 0 to the other 79 |

3. **Backpropagate** and nudge all 2.6 million weights slightly. Repeat over COCO's 118,000 training images for hundreds of passes.

Cells not assigned to any object are trained to output 0 for every class, which keeps background cells quiet.

### How YOLO has evolved

| Version | Year | Key change |
|---|---|---|
| YOLOv1 | 2016 | One grid, one network pass; fast but rough on small objects |
| YOLOv2–v3 | 2017–18 | Preset "anchor" box shapes, predictions at 3 scales |
| YOLOv5 | 2020 | Ultralytics' PyTorch version; easy to train and export |
| YOLOv8 | 2023 | Anchor-free, separate box and class branches in the head |
| YOLOv10 | 2024 | Trained to give one box per object, so NMS isn't needed |
| YOLO11 | 2024 | New `C3k2` blocks and a `C2PSA` attention block (used in this project) |
| YOLO26 | 2025–26 | Removes both DFL and NMS for simpler, edge-friendly models |

YOLO26 uses a dual-head design so it produces one box per object without NMS, and drops DFL entirely ([Ultralytics YOLO26 paper](https://arxiv.org/pdf/2606.03748)). Without those two steps, exported models convert more cleanly to ONNX, TensorRT, CoreML and TFLite and are easier to quantise to INT8 ([overview](https://arxiv.org/pdf/2510.09653)). That makes it a good candidate for `DETECTOR_WEIGHTS` when moving this project to an edge device.

## Files

```
app.py      browser UI (add photos, manage, train, test)
live.py     webcam window   (python live.py --camera 1 --threshold 0.7)
core.py     detection + recognition logic and all settings
ALGORITHM.md  the algorithm explained in detail
data/cats/<name>/   your photos      data/cat_model.npz   trained model
```

## Troubleshooting

- **The webcam won't open.** Close other apps that use the camera (Zoom, Teams), or try `start_live.bat --camera 1`.
- **It's slow.** Lower the resolution with `python live.py --width 640`. An NVIDIA GPU is used automatically if you install the CUDA build of PyTorch.
- **A cat isn't detected at all.** Lower `--conf` (for example `--conf 0.25`). Detection works best when the whole cat is visible.
