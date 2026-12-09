# How the cat detector works: the algorithm in detail

This document walks through every stage of the recognition pipeline as it runs in `core.py` and `live.py`, with the formulas, the settings that control each stage, and a worked example with real numbers. For a plain-language version with pictures, see ["How it works, explained simply" in the README](README.md#how-it-works-explained-simply). The reference numbers in square brackets, like [8], match the [list at the end](#references).

> **A note from me.** I wrote this document while teaching myself computer vision from the ground up, and this cat detector is the project where I started. My goal is to learn the fundamentals properly and then apply them quickly to real things around us. Everything here is my own understanding, checked against the [references](#references) as carefully as I can, but I'm a learner, so read it critically and trust the original papers where they differ. This is a learning project, not a production system; see the [disclaimer in the README](README.md#disclaimer).

## Before you start: what to learn first

This document assumes some background. If a topic below is new to you, learn it first: each one takes an evening to a weekend with the free resources listed, and together they cover everything used in the sections that follow. If you only want the intuition, the [README guide](README.md#how-it-works-explained-simply) needs none of this.

### Suggested learning path

```mermaid
flowchart LR
    A["1 · Python + NumPy"] --> B["2 · Vectors and<br/>matrices"]
    B --> C["3 · Derivatives and<br/>the chain rule"]
    C --> D["4 · Probability<br/>basics"]
    D --> E["5 · Images as arrays"]
    E --> F["6 · Neural networks<br/>and training"]
    F --> G["7 · CNNs"]
    G --> H["8 · Object detection"]
    H --> I["9 · Embeddings and<br/>nearest neighbours"]
```

### 1. Programming foundations

| Topic | What you should be able to do | Where it's used here | Free resource |
|---|---|---|---|
| **Python basics** | Read functions, loops, lists, dictionaries, classes | All of `core.py`, `live.py`, `app.py` | [Official Python tutorial](https://docs.python.org/3/tutorial/) |
| **NumPy arrays** | Create arrays, index and slice them, understand `shape`, `@` (matrix multiply), `axis=` in `mean` / `sort` | Images, fingerprints, similarity matrix (sections 4–6) | [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) |
| **OpenCV basics** (optional) | Read and resize an image, draw a rectangle, open a webcam | Cropping (section 3), live window (section 8) | [OpenCV-Python tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html) |

### 2. Maths foundations

| Topic | What you should understand | Where it's used here | Free resource |
|---|---|---|---|
| **Vectors** | A list of numbers as an arrow; length (norm); dot product; the angle between two vectors | Fingerprints, normalising, cosine similarity (sections 4.3, 6.1, 7) | [3Blue1Brown: Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra), chapters 1–3 and 9 |
| **Matrices** | A matrix as a table of numbers; matrix multiplication | Comparing all fingerprints at once, `Q @ E.T` (section 6.1) | Same series, chapters 3–4; [Khan Academy: linear algebra](https://www.khanacademy.org/math/linear-algebra) |
| **Derivatives and the chain rule** | What a slope / gradient is; how the chain rule combines slopes | How YOLO and the classifier were trained (sections 2.6, and Step 3 of the README) | [3Blue1Brown: Essence of calculus](https://www.3blue1brown.com/topics/calculus), chapters 1–4 |
| **Exponentials and logarithms** | What e^x does; why dividing by a small number before e^x exaggerates gaps | Softmax with temperature (section 6.3) | [Khan Academy: algebra 2, exponential models](https://www.khanacademy.org/math/algebra2) |
| **Basic probability and statistics** | Probabilities that add up to 1; mean; percentiles | Confidence (6.3), the "Unknown" floor using the 5th percentile (5.3), smoothing by averaging (8) | [Khan Academy: statistics and probability](https://www.khanacademy.org/math/statistics-probability) |

### 3. Machine-learning foundations

| Topic | What you should understand | Where it's used here | Free resource |
|---|---|---|---|
| **Images as arrays** | A colour image is height × width × 3 numbers; RGB vs BGR order; resizing and cropping | Preparing images for both networks (sections 2.1, 4.1) | [Stanford CS231n: image classification notes](https://cs231n.github.io/classification/) |
| **Neural networks and training** | Layers, weights, activation functions; loss; gradient descent; backpropagation | How the pretrained networks learned (2.6, 4.4) | [3Blue1Brown: Neural networks](https://www.3blue1brown.com/topics/neural-networks), chapters 1–4; reference [1], chapters 6–8 |
| **Convolutional neural networks (CNNs)** | Convolution filters, stride, feature maps, pooling; why deep layers see bigger patterns | The backbone of both networks (2.2, 4.2) | [CS231n: convolutional networks](https://cs231n.github.io/convolutional-networks/); reference [1], chapter 9; references [2], [7] |
| **Transfer learning** | Reusing a network trained on one dataset as a feature extractor for another task | Why fingerprints work with only a few photos (1, 4.4) | [CS231n: transfer learning](https://cs231n.github.io/transfer-learning/); references [21], [22] |
| **Object detection** | Bounding boxes; confidence; IoU (intersection over union); non-maximum suppression; one-stage vs two-stage detectors | Stage 1 (section 2) | [Dive into Deep Learning, ch. 14: computer vision](https://d2l.ai/chapter_computer-vision/index.html); references [8], [17] |
| **Embeddings, similarity and k-nearest neighbours** | Representing items as vectors; cosine similarity; classifying by the closest labelled examples | Stage 5 (section 6) and the worked example (7) | [CS231n: k-nearest neighbour section](https://cs231n.github.io/classification/#nearest-neighbor-classifier); reference [24] |
| **Evaluation basics** | Accuracy; why you test on data the model hasn't seen (leave-one-out) | Self-test accuracy and floors (section 5.2–5.3) | [Google ML Crash Course: datasets, generalization](https://developers.google.com/machine-learning/crash-course) |

### Check yourself

You're ready for the rest of this document if you can answer these:

1. Two vectors have length 1. Their dot product is 0.97. What does that say about the angle between them?
2. Why does a 640 × 640 image give a 20 × 20 grid when the stride is 32?
3. If boxes A and B overlap by half of their combined area, what is their IoU?
4. Why should a photo's mirrored copy be removed when testing that photo (section 5.2)?
5. Scores are 0.90 and 0.88. With softmax at temperature 0.02, is the app more or less than 70% sure?

<details>
<summary>Answers</summary>

1. The angle is small (about 14°): the two fingerprints point almost the same way, so the photos look alike.
2. 640 ÷ 32 = 20, so each grid cell covers a 32 × 32 pixel patch.
3. 0.5. IoU is the overlapping area divided by the area the two boxes cover together.
4. The mirrored copy is almost identical to the original, so leaving it in would make the test far too easy and the accuracy misleadingly high.
5. The gap is 0.02, and 0.02 ÷ 0.02 = 1; 1 / (1 + e^−1) ≈ 73%, so more than 70%.

</details>

## Contents

1. [The big picture](#1-the-big-picture)
2. [Stage 1: detecting cats with YOLO11n](#2-stage-1-detecting-cats-with-yolo11n)
3. [Stage 2: cropping each cat](#3-stage-2-cropping-each-cat)
4. [Stage 3: turning a crop into a fingerprint with YOLO11s-cls](#4-stage-3-turning-a-crop-into-a-fingerprint-with-yolo11s-cls)
5. [Stage 4: what pressing Train actually does](#5-stage-4-what-pressing-train-actually-does)
6. [Stage 5: naming a cat with k-nearest neighbours](#6-stage-5-naming-a-cat-with-k-nearest-neighbours)
7. [Worked example with real numbers](#7-worked-example-with-real-numbers)
8. [Stage 6: smoothing in live mode](#8-stage-6-smoothing-in-live-mode)
9. [Cost of each stage](#9-cost-of-each-stage)
10. [Settings and what they change](#10-settings-and-what-they-change)
11. [Known limitations and how to improve them](#11-known-limitations-and-how-to-improve-them)

---

## 1. The big picture

The system answers two separate questions, with a different tool for each:

| Question | Tool | Learned from |
|---|---|---|
| Where are the cats in this image? | YOLO11n object detector [8, 19] | COCO dataset (~118k images, 80 object classes) [10], trained by Ultralytics |
| What does this cat look like, as numbers? | YOLO11s-cls image classifier, minus its last layer [19] | ImageNet (~1.28M images, 1,000 classes) [5], trained by Ultralytics |
| Which of *my* cats is it? | k-nearest neighbours on fingerprints [24] | Your 15 to 30 photos per cat |

Only the last row involves your data, and it involves no neural-network training at all. This approach is called **transfer learning with a frozen feature extractor** [21, 22]: a network trained on a large general dataset is reused as-is, and only a lightweight decision rule is fitted to the new task.

```mermaid
flowchart TD
    A["Webcam frame<br/>e.g. 1280×720 BGR"] --> B["Letterbox to 640<br/>normalise 0–1"]
    B --> C["YOLO11n<br/>~8,400 candidate boxes"]
    C --> D["Keep cat + dog classes<br/>confidence ≥ 0.35"]
    D --> E["NMS per class<br/>+ cross-class dedupe IoU 0.6"]
    E --> F["Crop each box<br/>+8% padding"]
    F --> G["Resize + centre-crop 224×224"]
    G --> H["YOLO11s-cls backbone<br/>global average pool"]
    H --> I["512-number fingerprint<br/>scaled to length 1"]
    I --> J["Cosine similarity vs<br/>every stored fingerprint"]
    S[("Stored fingerprints<br/>data/cat_model.npz")] --> J
    J --> K["Top-3 mean per cat"]
    K --> L["Softmax with temperature"]
    L --> M{"Decide"}
    M --> N1["Cat name + %"]
    M --> N2["Not sure"]
    M --> N3["Unknown"]
```

---

## 2. Stage 1: detecting cats with YOLO11n

**Code:** `CatBrain.detect()` in `core.py`.

### 2.1 Preparing the image

The frame (any size, in OpenCV's BGR colour order) is resized so its longer side is 640 pixels, keeping the aspect ratio, and padded with grey to a multiple of 32 pixels. This is called *letterboxing*: it avoids stretching the cat. Pixel values are converted to RGB and divided by 255 so they lie between 0 and 1.

### 2.2 The network

YOLO11n is the smallest model of the YOLO11 family: about **2.6 million parameters**. It has three parts:

| Part | What it does |
|---|---|
| **Backbone** | Stacked convolution blocks (`Conv`, `C3k2`) shrink the image step by step while extracting features, ending in an `SPPF` block (pools at several sizes to see context) and a `C2PSA` block (a small self-attention layer that lets distant parts of the image inform each other). |
| **Neck** | A feature pyramid (FPN [12] + PAN [13]) mixes coarse, high-level features with fine, detailed ones, so small and large cats are both found. |
| **Head** | Predicts boxes at three scales. Each output cell predicts one box and 80 class scores. |

The three scales have *strides* of 8, 16 and 32 pixels. For a 640×640 input that gives grids of 80×80, 40×40 and 20×20 cells:

```
80×80 + 40×40 + 20×20 = 6,400 + 1,600 + 400 = 8,400 candidate boxes per image
```

Fine grids catch small or distant cats; coarse grids catch cats that fill the frame.

### 2.3 How one cell describes a box

YOLO11 is *anchor-free*: each cell predicts the distances from its own centre to the box's left, top, right and bottom edges. Instead of predicting each distance as a single number, it predicts a probability distribution over 16 possible values (`reg_max = 16`) and takes the expected value. This is called **Distribution Focal Loss (DFL)** box regression [14], and it gives sharper edges when the boundary is blurry, such as fluffy fur.

Each cell also outputs 80 class scores, each squashed to 0–1 with a sigmoid. A box's **confidence** is its highest class score. There is no separate "is there an object here" score in YOLO11.

### 2.4 Filtering: class and confidence

`core.py` keeps only two COCO classes, set in `DETECT_CLASSES`:

| COCO id | Class | Why |
|---|---|---|
| 15 | cat | The target. |
| 16 | dog | Cats curled up, seen from behind or in poor light are often scored as "dog". |

Then every candidate with confidence below `DETECT_CONFIDENCE` (0.35 in live mode, 0.25 when building training data) is dropped.

### 2.5 Non-maximum suppression (NMS)

NMS is a long-standing step in computer vision [17].

One cat typically lights up several neighbouring cells, so many boxes cover the same cat. NMS keeps only the best one. Overlap is measured with **Intersection over Union (IoU)**:

$$\text{IoU}(A, B) = \frac{\text{area}(A \cap B)}{\text{area}(A \cup B)}$$

IoU is 1 for identical boxes and 0 for boxes that don't touch. The NMS algorithm:

```
sort boxes by confidence, highest first
kept = []
for each box b:
    if IoU(b, k) < threshold for every k in kept:
        kept.append(b)
```

Ultralytics runs NMS **per class**, so a "cat" box and a "dog" box on the same animal do not suppress each other. `core.py` therefore runs a second, class-agnostic pass with an IoU threshold of 0.6 (the same algorithm, written out in `detect()` using the `iou()` helper), so each animal ends up with exactly one box.

### 2.6 How YOLO11n was trained (background)

You don't retrain it, but it helps to know what it learned. Ultralytics trained it on COCO with three losses added together: a **CIoU loss** [15] (box overlap, also penalising wrong centre and aspect ratio), the **DFL loss** (the edge distributions above) and a **binary cross-entropy loss** on the 80 class scores. A *task-aligned assigner* [16] decides which cells are responsible for each real object during training.

---

## 3. Stage 2: cropping each cat

**Code:** `CatBrain.crop()`.

Each box is widened by `CROP_PADDING` (8%) of its width and height on every side, then clipped to the image edges:

```
pad_x = 0.08 × (x2 − x1)          pad_y = 0.08 × (y2 − y1)
crop  = image[y1 − pad_y : y2 + pad_y,  x1 − pad_x : x2 + pad_x]
```

The padding keeps ear tips, whiskers and tail edges that a tight box can cut off, which are often the features that tell two cats apart.

---

## 4. Stage 3: turning a crop into a fingerprint with YOLO11s-cls

**Code:** `CatBrain.embed()`.

### 4.1 Preparing the crop

Ultralytics' classifier preprocessing applies, in order:

1. **Resize** so the *shorter* side is 224 pixels (aspect ratio kept).
2. **Centre-crop** to 224×224.
3. Convert to a tensor with values between 0 and 1.

Step 2 matters: for a wide box, such as a cat lying stretched out, the left and right ends are cut away. See [limitations](#11-known-limitations-and-how-to-improve-them).

### 4.2 The network and where the fingerprint comes from

YOLO11s-cls (about **6.7 million parameters**, including its 1,000-class output layer) is built from these layers:

```
Conv → Conv → C3k2 → Conv → C3k2 → Conv → C3k2 → Conv → C3k2 → C2PSA → Classify
```

As the image moves through the stack, each layer combines the previous layer's features into more abstract ones:

| Depth | Typical features | Spatial size (approx.) |
|---|---|---|
| First convolutions | Edges, colour blobs, fur direction | 112×112, 56×56 |
| Middle `C3k2` blocks | Textures: tabby stripes, patches, spots | 28×28, 14×14 |
| Last `C3k2` + `C2PSA` | Parts and shapes: ear shape, eye placement, face mask, overall body colour | 7×7 |

`model.embed()` stops one layer before the end: it takes the output of the `C2PSA` layer (the second-to-last layer), a stack of 512 feature maps of 7×7, and **averages each map over its 49 positions** (global average pooling [23]). The result is a list of **512 numbers**. Each number roughly answers "how strongly does feature *j* appear anywhere in this cat?".

The final `Classify` layer, which would turn those 512 numbers into scores for 1,000 ImageNet classes ("tabby cat", "Egyptian cat", "tiger cat"…), is not used.

### 4.3 Normalising

Each fingerprint **f** is divided by its length, so it becomes a *unit vector*:

$$\hat{f} = \frac{f}{\lVert f \rVert}, \qquad \lVert f \rVert = \sqrt{f_1^2 + f_2^2 + \dots + f_{512}^2}$$

After this, only the *direction* of the vector carries information, not how strong the features are overall. That makes the comparison less sensitive to brightness and contrast.

### 4.4 Why a network trained on other images works

ImageNet [5] contains many cat, animal and texture classes, so the network had to learn features that separate a tabby from a tortoiseshell, a long-haired cat from a short-haired one, and black fur from grey. Those same features usually separate *your* two cats too, especially if they differ in colour or pattern; features from networks trained this way are known to transfer well to new recognition tasks [21, 22]. They are less reliable for two cats of the same colour and coat, because the network was never asked to tell individuals apart.

---

## 5. Stage 4: what pressing Train actually does

**Code:** `CatBrain.train()` and `CatBrain._self_test()`.

### 5.1 Building the fingerprint library

```
for each cat c (a folder in data/cats/):
    for each photo p of c:
        image = load(p), rotated upright using the photo's EXIF orientation
        boxes = detect(image, confidence ≥ 0.25)
        if boxes:
            crop = biggest box by area          # assumed to be cat c
        else:
            crop = whole photo                  # close-ups often aren't detected
        add fingerprint(crop)            with label c
        add fingerprint(mirror(crop))    with label c   # free extra example
save all fingerprints, labels and cat names to data/cat_model.npz
```

With 25 photos per cat and two cats, the library holds 100 fingerprints of 512 numbers each, about 200 KB.

The lower detection threshold (0.25 instead of 0.35) means more training photos get a proper crop. If the cat still isn't found, the whole photo is used; the report in tab 3 lists those photos.

### 5.2 Self-test accuracy (leave-one-photo-out)

To estimate how well recognition will work, each photo is classified as if it were new, using only the *other* photos:

```
for each photo p:
    remove p's two fingerprints (original + mirror) from the library
    classify p's original fingerprint against what's left
    count it correct if the top-scoring cat is p's real cat
accuracy = correct / number of photos
```

Removing the mirror as well is important. A photo's mirror image is almost identical to it, so leaving it in would make every test trivially correct.

### 5.3 Learning the "Unknown" floor per cat

The same leave-one-out pass also records, for each photo, its top-3 score against **its own cat's** other photos. This shows how similar a genuine new photo of that cat usually is. For each cat c:

$$\text{floor}_c = \text{P}_5\big(\text{own-cat scores of } c\text{'s photos}\big) - \text{margin}$$

P5 is the 5th percentile: 95% of that cat's real photos scored above it. The margin is `UNKNOWN_MARGIN` (0.05), a safety gap because live webcam frames are usually a bit worse than the training photos. A cat with fewer than 3 photos gets a floor of 0, which disables Unknown for it.

---

## 6. Stage 5: naming a cat with k-nearest neighbours

k-nearest neighbours is a classic classification rule: label a new example by the labelled examples closest to it [24].

**Code:** `CatBrain._class_scores()`, `confidences()` and `decide()`.

### 6.1 Cosine similarity

For unit vectors, cosine similarity is just the dot product:

$$\text{sim}(\hat{q}, \hat{e}) = \hat{q} \cdot \hat{e} = \sum_{j=1}^{512} q_j \, e_j = \cos\theta$$

where θ is the angle between the two fingerprints. 1 means the same direction (looks the same), 0 means unrelated. In practice, fingerprints from this network are mostly positive numbers, so similarities between any two cats tend to stay well above 0. Differences of a few hundredths matter, which is why the temperature in 6.3 is small.

All similarities are computed at once as a matrix product: `sims = Q @ E.T`, where **Q** holds the new fingerprints and **E** the stored ones.

### 6.2 Top-k mean per cat

For each cat c, the k = 3 highest similarities among that cat's stored fingerprints are averaged (`TOP_K`; fewer if the cat has fewer fingerprints):

$$s_c = \frac{1}{k} \sum_{i \in \text{top-}k(c)} \text{sim}(\hat{q}, \hat{e}_i)$$

This is a middle ground between two simpler rules:

| Rule | Problem |
|---|---|
| Nearest single photo (k = 1) | One unusual photo (a blurry one, or one where the other cat is in view) can win on its own. |
| Average of *all* the cat's photos | A cat photographed in many poses gets a diluted score; the few photos in a matching pose are outvoted. |
| **Top-3 mean** | Needs agreement from a few photos but still rewards a close pose match. |

### 6.3 Softmax with temperature

Dividing scores by a temperature before the softmax is a standard way to control how peaked the output is [26].

The scores are turned into percentages that add up to 100%:

$$\text{conf}_c = \frac{e^{\,s_c / T}}{\sum_{c'} e^{\,s_{c'} / T}}$$

`TEMPERATURE` T = 0.02. With two cats, only the gap between the scores matters:

$$\text{conf}_{\text{best}} = \frac{1}{1 + e^{-\Delta / T}}, \qquad \Delta = s_{\text{best}} - s_{\text{other}}$$

| Score gap Δ | Δ / T | Confidence of the better cat |
|---|---|---|
| 0.000 | 0 | 50% |
| 0.005 | 0.25 | 56% |
| 0.010 | 0.5 | 62% |
| 0.020 | 1 | 73% |
| 0.040 | 2 | 88% |
| 0.060 | 3 | 95% |
| 0.100 | 5 | 99% |

In the code, the highest score is subtracted before taking the exponential (`scores − scores.max()`). This gives the same result but avoids overflow, because e^(1/0.02) = e^50 is a very large number.

### 6.4 The decision rule

```
best      = cat with the highest confidence
if s_best < floor_best:        → "Unknown"      (unlike any of your cats)
elif conf_best < threshold:    → "Not sure"     (looks like a mix of your cats)
else:                          → best, conf_best
```

`threshold` is `UNKNOWN_THRESHOLD` (0.60), also adjustable with the slider in tab 4 and the + / − keys in the live window.

The order matters. Confidence is *relative*: it only says which of your cats is the better match, and it always adds up to 100%. A stranger cat can still get "99% Bò" if it is slightly closer to Bò than to Mướp. The floor is *absolute*: it checks the raw similarity against what is normal for that cat, so it catches strangers. Score-based rejection like this is a common baseline for spotting inputs unlike the training data [28].

---

## 7. Worked example with real numbers

To make the arithmetic visible, imagine fingerprints with 3 numbers instead of 512. Each cat has 3 training photos (mirrors left out for simplicity). All vectors below are already scaled to length 1.

**Stored fingerprints**

| Photo | f₁ | f₂ | f₃ |
|---|---|---|---|
| Mướp 1 | 0.943 | 0.314 | 0.105 |
| Mướp 2 | 0.873 | 0.436 | 0.218 |
| Mướp 3 | 0.921 | 0.217 | 0.325 |
| Bò 1 | 0.206 | 0.928 | 0.309 |
| Bò 2 | 0.318 | 0.848 | 0.424 |
| Bò 3 | 0.101 | 0.858 | 0.504 |

Think of f₁ as "orange fur", f₂ as "black fur" and f₃ as "white patches". Mướp, an orange tabby, points mostly along f₁; Bò, a black-and-white tuxedo cat, points along f₂ with some f₃.

**Floors learned at Train.** Each Mướp photo's average similarity to the other two Mướp photos is 0.977, 0.976 and 0.970; the 5th percentile is 0.971, so Mướp's floor is 0.971 − 0.05 = **0.921**. Bò's comes out at **0.924** the same way.

**Three new frames**

| Frame | Fingerprint | Similarity to Mướp 1, 2, 3 | Similarity to Bò 1, 2, 3 | Mướp score | Bò score | Confidence | Result |
|---|---|---|---|---|---|---|---|
| A: Mướp at the bowl | (0.925, 0.315, 0.210) | 0.994, 0.991, 0.989 | 0.549, 0.651, 0.470 | 0.991 | 0.557 | Mướp 100% | **Mướp 100%** |
| B: blurry, half in shadow | (0.654, 0.654, 0.381) | 0.862, 0.939, 0.867 | 0.860, 0.924, 0.819 | 0.889 | 0.868 | Mướp 75% | **Unknown** (0.889 < Mướp's floor 0.921) |
| C: an all-white neighbour's cat | (0.102, 0.205, 0.973) | 0.263, 0.391, 0.455 | 0.513, 0.619, 0.677 | 0.370 | 0.603 | Bò 100% | **Unknown** (0.603 < Bò's floor 0.924) |

Mướp's score for frame B is the mean of all three similarities (0.862 + 0.939 + 0.867) / 3 = 0.889; Bò's is 0.868. The gap of 0.022 gives e^(0.022 / 0.02) ≈ 3.0, so Mướp gets 3.0 / (3.0 + 1) ≈ 75%.

Step by step for frame A's first similarity:

```
0.925 × 0.943  +  0.315 × 0.314  +  0.210 × 0.105
= 0.872 + 0.099 + 0.022
= 0.994  (rounded)
```

Frame B shows the floor at work even when confidence looks acceptable: 75% would pass the 0.60 threshold, but the raw similarity of 0.889 is lower than any real Mướp photo produced in training, so the app refuses to guess. With a larger `UNKNOWN_MARGIN` (for example 0.08, floor 0.891) the result would still be Unknown; at 0.10 (floor 0.871) it would become **Mướp 75%**.

Frame C shows why confidence alone is not enough: the stranger gets "Bò 100%", because it is *relatively* closer to Bò, but its similarity of 0.603 is far below anything a real Bò photo produces.

---

## 8. Stage 6: smoothing in live mode

**Code:** the `Smoother` class and the main loop in `live.py`.

A single frame can mislead: a turned head, motion blur or a sudden shadow shifts the fingerprint. The live window therefore averages each cat's raw scores over time before deciding.

```
tracks = []                                  # each: last box + last 8 score vectors
every frame:
    boxes, scores = identify(frame)          # raw top-3 scores per cat, per box
    for each box b:
        t = track whose last box overlaps b the most
        if t exists and IoU(t.box, b) > 0.3:
            continue t                        # same cat as before
        else:
            start a new track
        t.history.append(b.scores)            # keeps only the last 8
        smoothed = mean(t.history)
        label = decide(smoothed, threshold)   # same rule as section 6.4
    drop tracks that found no box this frame
```

Design choices:

- **Scores are averaged, not labels.** Averaging the raw similarities keeps the information about *how close* each frame was, instead of a majority vote of names.
- **Greedy IoU matching** is enough for two cats that rarely overlap. It needs no extra library, unlike full trackers such as ByteTrack.
- **8 frames** is about a quarter to half a second at typical CPU speeds: long enough to hide single bad frames, short enough that a label changes quickly when a different cat walks in.
- A track that loses its box for one frame starts again from an empty history. This is the main thing to improve if cats are often partly hidden.

The frame-rate shown in the corner is an exponential moving average, `fps = 0.9 × fps + 0.1 × (1 / frame_time)`, so it reads steadily.

---

## 9. Cost of each stage

Per frame, on a CPU:

| Stage | Work | Relative cost |
|---|---|---|
| YOLO11n detection | ~6.7 billion floating-point operations at 640×640 | Highest |
| YOLO11s-cls fingerprint | ~1.5 billion floating-point operations at 224×224, **per cat** | Medium, grows with the number of cats in view |
| Similarity | (cats in view) × (stored fingerprints) × 512 multiply-adds, e.g. 2 × 100 × 512 ≈ 100k | Negligible |
| Softmax, decision, smoothing | A handful of numbers | Negligible |

Practical consequences:

- The stored library could hold thousands of photos with no visible slowdown.
- To go faster, lower the camera resolution (`--width 640`), process every 2nd frame, or move the networks to a GPU or NPU. See the edge AI roadmap discussed with the project.

---

## 10. Settings and what they change

All in `core.py` unless noted.

| Setting | Default | Raise it to… | Lower it to… |
|---|---|---|---|
| `DETECT_CONFIDENCE` (`--conf` in live) | 0.35 | Reduce false boxes on cushions and bags | Catch cats in the dark or far away |
| `DETECT_CLASSES` | `[15, 16]` (cat, dog) | — | `[15]` if dogs live in the house too |
| `CROP_PADDING` | 0.08 | Include more surroundings (ears, tail) | Exclude background (another cat nearby) |
| `TOP_K` | 3 | Smooth over more photos (needs 30+ per cat) | Reward exact pose matches |
| `TEMPERATURE` | 0.02 | Make the app more cautious (lower percentages) | Make it more decisive |
| `UNKNOWN_THRESHOLD` (slider, + / −) | 0.60 | Say "Not sure" more often, fewer wrong names | Name a cat more often |
| `UNKNOWN_MARGIN` | 0.05 | Fewer "Unknown" for your own cats | Catch strangers more strictly |
| `Smoother(history=8)` in `live.py` | 8 | Steadier labels, slower to react | Faster reaction, more flicker |
| `EMBEDDER_WEIGHTS` | `yolo11s-cls.pt` | `yolo11m-cls.pt`: richer fingerprints, slower | `yolo11n-cls.pt`: faster, less detail |

Change one setting at a time, press **Train** again if it affects training (`UNKNOWN_MARGIN`, `EMBEDDER_WEIGHTS`, `CROP_PADDING`), and compare the self-test accuracy.

---

## 11. Known limitations and how to improve them

| Limitation | Why it happens | Improvement |
|---|---|---|
| A cat lying stretched out may be recognised less reliably | The classifier's centre-crop to a square cuts off both ends of a wide box | Pad the crop to a square (letterbox) before `embed()` instead of letting it be cropped |
| Two cats with the same coat get confused | The fingerprint network learned *categories* (breeds, colours), not individuals | Add more varied photos; try `yolo11m-cls.pt`; or fine-tune a detector with one class per cat (see README) |
| Colour changes under lamp light or IR night vision | Colour features dominate the fingerprint | Add training photos taken in those conditions, from the actual camera |
| Both cats close together get one box | Boxes overlapping by more than 60% are merged by the cross-class dedupe | Lower the dedupe IoU in `detect()` to around 0.45 |
| The percentages are not true probabilities | Softmax with a fixed temperature is a scaling rule, not a calibrated model [27] | Fit T on the self-test results, or switch to logistic regression on the fingerprints |
| A partly hidden cat restarts its smoothing history | The tracker forgets a track as soon as one frame has no matching box | Keep tracks alive for a few missed frames |
| Floors are rough with few photos | The 5th percentile of 15 numbers is close to the minimum | Use 25+ photos per cat |

---

## References

The same list as in the README.

**Deep learning basics**

1. Goodfellow, I., Bengio, Y. & Courville, A. (2016). *Deep Learning*. MIT Press. [deeplearningbook.org](https://www.deeplearningbook.org)
2. LeCun, Y., Bottou, L., Bengio, Y. & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324. [doi:10.1109/5.726791](https://doi.org/10.1109/5.726791)
3. Rumelhart, D. E., Hinton, G. E. & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. [doi:10.1038/323533a0](https://doi.org/10.1038/323533a0)
4. LeCun, Y., Bengio, Y. & Hinton, G. (2015). Deep learning. *Nature*, 521, 436–444. [doi:10.1038/nature14539](https://doi.org/10.1038/nature14539)
5. Russakovsky, O. et al. (2015). ImageNet Large Scale Visual Recognition Challenge. *International Journal of Computer Vision*, 115, 211–252. [arXiv:1409.0575](https://arxiv.org/abs/1409.0575)
6. Krizhevsky, A., Sutskever, I. & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. *Advances in Neural Information Processing Systems 25*. [NeurIPS proceedings](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks)
7. Zeiler, M. D. & Fergus, R. (2014). Visualizing and understanding convolutional networks. *ECCV*. [arXiv:1311.2901](https://arxiv.org/abs/1311.2901)

**Finding objects (YOLO)**

8. Redmon, J., Divvala, S., Girshick, R. & Farhadi, A. (2016). You Only Look Once: Unified, real-time object detection. *CVPR*. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640)
9. Girshick, R., Donahue, J., Darrell, T. & Malik, J. (2014). Rich feature hierarchies for accurate object detection and semantic segmentation. *CVPR*. [arXiv:1311.2524](https://arxiv.org/abs/1311.2524)
10. Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context. *ECCV*. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312)
11. Redmon, J. & Farhadi, A. (2018). YOLOv3: An incremental improvement. [arXiv:1804.02767](https://arxiv.org/abs/1804.02767)
12. Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B. & Belongie, S. (2017). Feature pyramid networks for object detection. *CVPR*. [arXiv:1612.03144](https://arxiv.org/abs/1612.03144)
13. Liu, S., Qi, L., Qin, H., Shi, J. & Jia, J. (2018). Path aggregation network for instance segmentation. *CVPR*. [arXiv:1803.01534](https://arxiv.org/abs/1803.01534)
14. Li, X. et al. (2020). Generalized focal loss: Learning qualified and distributed bounding boxes for dense object detection. *NeurIPS*. [arXiv:2006.04388](https://arxiv.org/abs/2006.04388)
15. Zheng, Z. et al. (2020). Distance-IoU loss: Faster and better learning for bounding box regression. *AAAI*. [arXiv:1911.08287](https://arxiv.org/abs/1911.08287)
16. Feng, C., Zhong, Y., Gao, Y., Scott, M. R. & Huang, W. (2021). TOOD: Task-aligned one-stage object detection. *ICCV*. [arXiv:2108.07755](https://arxiv.org/abs/2108.07755)
17. Neubeck, A. & Van Gool, L. (2006). Efficient non-maximum suppression. *18th International Conference on Pattern Recognition (ICPR)*, 3, 850–855. [doi:10.1109/ICPR.2006.479](https://doi.org/10.1109/ICPR.2006.479)
18. Wang, A. et al. (2024). YOLOv10: Real-time end-to-end object detection. [arXiv:2405.14458](https://arxiv.org/abs/2405.14458)
19. Jocher, G. & Qiu, J. (2024). Ultralytics YOLO11 (software). [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
20. Jocher, G. et al. (2026). Ultralytics YOLO26: Unified real-time end-to-end vision models. [arXiv:2606.03748](https://arxiv.org/abs/2606.03748)

**Describing and comparing cats**

21. Razavian, A. S., Azizpour, H., Sullivan, J. & Carlsson, S. (2014). CNN features off-the-shelf: An astounding baseline for recognition. *CVPR Workshops*. [arXiv:1403.6382](https://arxiv.org/abs/1403.6382)
22. Yosinski, J., Clune, J., Bengio, Y. & Lipson, H. (2014). How transferable are features in deep neural networks? *NeurIPS*. [arXiv:1411.1792](https://arxiv.org/abs/1411.1792)
23. Lin, M., Chen, Q. & Yan, S. (2014). Network in network. *ICLR*. [arXiv:1312.4400](https://arxiv.org/abs/1312.4400)
24. Cover, T. & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27. [doi:10.1109/TIT.1967.1053964](https://doi.org/10.1109/TIT.1967.1053964)
25. Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. *Philosophical Magazine*, 2(11), 559–572. [doi:10.1080/14786440109462720](https://doi.org/10.1080/14786440109462720)

**Making the decision**

26. Hinton, G., Vinyals, O. & Dean, J. (2015). Distilling the knowledge in a neural network. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
27. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
28. Hendrycks, D. & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. *ICLR*. [arXiv:1610.02136](https://arxiv.org/abs/1610.02136)

**Example photo**

29. van der Walt, S. et al. (2014). scikit-image: Image processing in Python. *PeerJ*, 2, e453. [doi:10.7717/peerj.453](https://doi.org/10.7717/peerj.453). Photo: "Chelsea the cat", CC0.
