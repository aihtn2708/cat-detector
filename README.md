# 🐱 Cat Detector

Teach your PC to tell your cats apart from photos, then watch it name them live on your webcam.
Everything runs locally. No GPU or cloud needed.

## How it works

1. **Find the cats.** YOLO11 is pretrained to detect "cat", so it puts a box around every cat in the frame.
2. **Fingerprint each cat.** A pretrained image network turns each cat crop into a vector of numbers.
3. **Compare.** Each new cat is compared with the fingerprints from your photos, and the closest match wins.

Because step 3 is only a comparison, "training" takes seconds and works with 15 to 30 photos per cat.

Throughout this README the example uses two cats: **Mướp**, an orange tabby, and **Xám**, a grey cat. For the full explanation, see the [illustrated walkthrough](#illustrated-walkthrough-how-a-computer-sees-and-learns), [How recognition works](#how-recognition-works) and [How YOLO works](#how-yolo-works) below.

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

## Illustrated walkthrough: how a computer sees and learns

This section follows one photo of Mướp through the whole system, from raw pixels to the name on the screen. Every figure was produced by running this project's real models (YOLO11n and YOLO11s-cls) on the photo, except the two marked *simulated*.

> **About the example photos.** Mướp is played by "Chelsea the cat", a CC0 photo by Stefan van der Walt from the scikit-image sample data. Xám is the same photo recoloured grey, so the only difference between the two "cats" is fur colour. Real cats also differ in face shape, markings and size, so with your own photos the two groups are usually *further* apart than in these figures.

### 1. To a computer, an image is just numbers

![A photo of Mướp, an 8×8 patch zoomed in, and the red-channel numbers of that patch](docs/images/01_pixels.png)

A colour photo is a grid of pixels, and each pixel is three numbers from 0 to 255: red, green and blue. This photo of Mướp is 451 × 300 pixels × 3 colours = **405,900 numbers**. The patch above sits at the edge of her eye: the numbers drop from about 140 to about 20 as the pixels go from fur to dark pupil.

The model never sees "a cat". It only sees these numbers, and everything it does is arithmetic on them. The hard question of computer vision is: **which arithmetic turns 405,900 numbers into "this is Mướp"?**

### 2. Convolution: a small filter that slides over the image

![A 3×3 vertical-edge filter applied to the photo: whiskers, eye outlines and the nose light up](docs/images/02_convolution.png)

A *filter* (or *kernel*) is a tiny grid of weights, here 3 × 3. It slides across the image one position at a time. At each position, it multiplies the 9 pixels under it by its 9 weights and adds them up:

$$\text{output}(x, y) = \sum_{i=-1}^{1} \sum_{j=-1}^{1} w_{i,j} \cdot \text{pixel}(x + i, y + j)$$

The filter in the middle has negative weights on the left and positive weights on the right. Where the image is flat, the two sides cancel and the output is about 0. Where the brightness jumps from dark to light, as at a vertical whisker or the side of an eye, the output is large. That one filter has turned the photo into a map of **vertical edges**. Turning the same filter 90° finds horizontal edges (right).

That's the whole trick of a convolutional neural network (CNN): **stack many filters, layer after layer**. The first layer finds edges and colours. The next layer runs filters over *those* maps, finding edges arranged into corners, stripes and curves. Deeper layers combine those into fur patterns, eyes and ear shapes.

### 3. Learning: the network finds its own filters

The filter above was written by hand. A real network has millions of weights; YOLO11s-cls has about 6.7 million. Nobody writes those. They are **learned from examples** in a loop:

```mermaid
flowchart LR
    A["Show an image<br/>with its answer"] --> B["Forward pass<br/>network guesses"]
    B --> C["Loss<br/>how wrong was it?"]
    C --> D["Backpropagation<br/>which weights caused the error?"]
    D --> E["Update<br/>nudge every weight a little"]
    E --> A
```

1. **Forward pass.** An image goes through the network, which outputs a guess, such as "70% tabby cat".
2. **Loss.** A single number measures how wrong the guess was. If the right answer was "Egyptian cat", the loss is high.
3. **Backpropagation.** Calculus (the chain rule) works out, for every one of the millions of weights, which direction would have made the loss smaller. That direction is the *gradient*.
4. **Update.** Every weight takes a small step against its gradient:

$$w_{\text{new}} = w - \eta \cdot \frac{\partial \text{Loss}}{\partial w}$$

where η, the *learning rate*, sets the step size. This is called **gradient descent**.

![Gradient descent on a 2-weight loss surface, and the loss falling over 25 steps](docs/images/03_gradient_descent.png)

The figure is *simulated* with just 2 weights so it can be drawn: each dot is one step, always moving downhill on the loss surface, and the error falls quickly at first and then levels off. A real network does exactly this in millions of dimensions, over millions of images.

After training on ImageNet's 1.28 million photos, these are the 32 filters the first layer of YOLO11s-cls ended up with:

![The 32 learned 3×3 colour filters from the first layer of YOLO11s-cls](docs/images/04_learned_filters.png)

Nobody designed them. Training discovered that detecting **colour contrasts** (green against magenta, orange against blue) and **light-to-dark edges** in different directions is a useful first step, the same idea as the hand-made filter in section 2. This is what "learning patterns" means: the network adjusts its filters until they respond to the patterns that help it give the right answers.

### 4. Layers build bigger patterns from smaller ones

![The 4 strongest feature maps from layers 1, 3, 5, 7 and 10 of YOLO11s-cls for the photo of Mướp](docs/images/05_feature_maps.png)

These are the network's real internal *feature maps* for Mướp's photo: each small image shows where one filter responded strongly (bright). Reading left to right:

| Layer | Size | What its maps show |
|---|---|---|
| 1 | 112 × 112, 32 maps | Still looks like the photo: outlines of eyes, nose and whiskers, colour regions |
| 3 | 56 × 56, 128 maps | Textures: fur stripes, whisker lines, the dark rings around the eyes |
| 5 | 28 × 28, 256 maps | Parts: blobs over the eyes and nose; the photo is no longer recognisable |
| 7 | 14 × 14, 256 maps | Larger parts and their layout; hard for a human to read |
| 10 | 7 × 7, 512 maps | Abstract "cat-ness" features, each covering a large area of the face |

Each step halves the size and adds more maps: the network trades *where* for *what*. With its final layer attached, the full network's top answers for this photo are **Egyptian cat 61%, tiger cat 30% and tabby 8%**, all ImageNet's names for kinds of striped cat. This project cuts the network off before that last layer and uses the 512 maps of layer 10 instead (step 6 below).

### 5. YOLO: from patterns to boxes

![The photo letterboxed to 640×640 with a 20×20 grid, each cell's cat score as a heat map, and 11 raw boxes merged into one](docs/images/06_yolo_grid_nms.png)

YOLO11n runs the same kind of layers, then a *head* that predicts on three grids at once. Mướp's face fills the frame, so only the coarse **20 × 20 grid** (cells of 32 pixels, meant for large objects) responds:

- **Left:** the photo is resized to 640 pixels and padded with grey bars (*letterboxing*), then divided into a 20 × 20 grid.
- **Middle:** every cell outputs a "cat" score. The cells around the centre of Mướp's face are the confident ones, up to **0.85**; background cells stay near 0.
- **Right:** **11** cells score above 0.05, and each proposes a box (white). Non-maximum suppression keeps the best one and deletes the boxes that overlap it, leaving **one box: cat 0.85**.

How YOLO is built and trained is explained in [How YOLO works](#how-yolo-works).

### 6. The fingerprint: 512 numbers per cat

![The 512-number fingerprints of two Mướp photos and one Xám photo](docs/images/07_fingerprints.png)

The box is cropped and passed through YOLO11s-cls up to layer 10. Each of its 512 maps is averaged into one number, giving a **fingerprint** of 512 numbers. Most numbers are near zero. A few dozen features fire strongly, and *which* ones fire describes the cat.

- The two Mướp photos (different crops, angles and lighting) fire mostly the same features: similarity **0.973**.
- Xám shares the "cat" features but not all of them: features 107 and 471 fire much more for orange Mướp, while 46, 268 and 334 fire more for grey Xám. Similarity to Mướp: **0.954**.

Similarity is the **cosine similarity** of the two fingerprints, where 1.0 means identical. The differences are only a few hundredths, which is why the app compares carefully rather than just picking the closest photo.

### 7. Telling Mướp from Xám

Training takes 20 photos of each cat (here, random crops, rotations, flips and brightness changes of the example) and stores their fingerprints. Comparing every photo with every other shows the pattern the app relies on:

![Similarity matrix: two bright blocks for same-cat pairs, darker blocks for Mướp–Xám pairs](docs/images/09_similarity_matrix.png)

Photos of the **same cat** average **0.976** similarity (the two bright squares); photos of **different cats** average **0.923**. As long as that gap exists, the cats can be told apart.

Squashing the 512 numbers down to 2 with PCA (principal component analysis) turns this into a map, where each dot is one training photo:

![Fingerprint map: Mướp's photos form one cluster, Xám's another; three new frames shown as stars](docs/images/08_fingerprint_map.png)

Three new frames, not in the training set, are placed on the map (stars). For each, the app averages the similarity to the **3 most similar photos** of each cat:

| New frame | Mướp score | Xám score | Confidence | Label |
|---|---|---|---|---|
| New photo of Mướp | 0.995 | 0.947 | Mướp 92% | **Mướp 92%** |
| New photo of Xám | 0.931 | 0.984 | Xám 93% | **Xám 93%** |
| Blurry, half-orange half-grey frame | 0.936 | 0.916 | Mướp 73% | **Mướp 73%**, just above the 0.926 "Unknown" floor |

The blurry frame lands between the clusters. It is still named, but only barely: with the confidence slider at 0.75, it would show **Not sure**. That's the behaviour you want for an unclear frame.

### 8. From scores to a decision

The **floor** is learned at Train: for each cat, it is how similar a genuine new photo of that cat usually is, minus a safety margin (here 0.926 for both cats). A frame whose best score is below the floor is **Unknown**, which catches strangers and other animals.

The **confidence** comes from a softmax, which turns the gap between the two cats' scores into percentages:

![Softmax curves: confidence of the best cat against the score gap, for temperatures 0.01, 0.02 and 0.05](docs/images/10_softmax.png)

With the default temperature T = 0.02, a gap of 0.02 gives 73%, and a gap of 0.05 gives about 92%. A smaller T makes the app more decisive; a larger T makes it more cautious. Below the minimum confidence (60%), the label is **Not sure**.

### 9. Live mode: one bad frame shouldn't flip the name

![Simulated per-frame confidence with dips, and the smoother 8-frame average](docs/images/11_smoothing.png)

In the webcam window, a single frame can mislead: Mướp turns her head, or the camera catches motion blur. This *simulated* example shows the single-frame confidence (grey) dropping below 60% several times; on its own, the label would flicker to Not sure. The app averages each cat's scores over the last 8 frames (orange). The dips are absorbed and the label stays **Mướp**.

### Summary: what was learned, and by whom

| Part | Learned from | What it learned |
|---|---|---|
| Filters in YOLO11n | COCO, 118,000 photos with boxes | What objects look like, and where their edges are |
| Filters in YOLO11s-cls | ImageNet, 1.28 million photos | Patterns that tell kinds of things apart: fur, colour, faces |
| Fingerprints of your photos | Your 15 to 30 photos per cat | Where *your* cats sit among those patterns |
| Floors, confidence, smoothing | Simple rules on the numbers above | When to name a cat, say Not sure, or say Unknown |

The deep learning (sections 2–5) was done once, by Ultralytics, on millions of images. Your part (sections 6–9) is fast, because it only measures where your cats sit in the space those networks already learned.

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

Three illustrative cases with two cats, Mướp and Xám (floors around 0.92):

| Case | Mướp score | Xám score | Confidence | Label |
|---|---|---|---|---|
| New photo close to Mướp's cluster | 0.98 | 0.72 | Mướp 100% | Mướp 100% |
| Halfway between the two clusters | 0.945 | 0.940 | Mướp 56%, Xám 44% | Not sure |
| A neighbour's cat, far from both | 0.70 | 0.72 | Xám 73% | Unknown (0.72 is below Xám's floor) |

The last row shows why the floor matters: percentages always add up to 100%, even for a cat the app has never seen, so confidence alone can't detect a stranger.

### Live mode: smoothing over 8 frames

In the webcam window, a cat's scores wobble from frame to frame because of lighting, motion blur or a turned head. `live.py` matches each box to the box in the previous frame that it overlaps most (more than 30% counts as the same cat), averages that cat's last 8 score sets, and only then applies the decision rules. The label settles in under a second instead of flickering.

### Why this design suits two cats

- **Few photos needed.** Seeing is borrowed from networks trained on millions of images; your 15 to 30 photos only show where each cat sits among the fingerprints.
- **No network training.** Adding a cat just adds saved fingerprints, so it takes seconds.
- **The trade-off.** The fingerprint network was never taught to tell your two cats apart. If they look very alike, their clusters overlap and more frames come out as Not sure.

When that happens, fine-tune a custom YOLO detector with one class per cat (for example Mướp and Xám), so the network learns exactly the differences that matter. The app's training photos can be turned into that labelled dataset automatically, since the detector already boxes the cat in each one.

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
