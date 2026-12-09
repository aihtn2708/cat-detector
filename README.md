# 🐱 Cat Detector

Teach your computer to recognise your own cats from a few photos, then watch it name them live through your webcam. Everything runs on your own computer: nothing is uploaded, and you don't need a special graphics card.

Throughout this guide, the example household has two cats:

- **Mướp**, an orange tabby with stripes
- **Bò**, a black-and-white "tuxedo" cat (Bò means "cow" in Vietnamese, after the black and white patches)

## About this project

This is the project where I started teaching myself **computer vision**, the field of making computers understand images.

I wanted to learn it properly, from the basics: what a pixel really is, how a network learns patterns, and how a detector finds an object. I also didn't want to stay in theory for months before building anything. So I picked something real from my own home, telling my two cats apart, and built it while learning each piece. Every idea in the guide below is one I had to understand to make this project work.

That's the approach I want to keep: **learn the fundamentals, then quickly apply them to real things around us**. If you're starting out in computer vision too, I hope this project shows that you can build something useful early, and understand why it works as you go.

> **Please read the [disclaimer](#disclaimer)** before using this project for anything beyond learning.

## What it does, in three steps

1. **Spot the cat.** The app looks at the picture and draws a box around every cat it can see.
2. **Describe the cat.** It studies what's inside the box and writes a short "description card" for that cat: a list of numbers that captures things like fur colour, stripes and face shape.
3. **Compare.** It compares that card with the cards made from your photos of Mướp and Bò, and picks the closest match.

"Training" only means making the description cards for your photos, so it takes seconds, and 15 to 30 photos per cat are enough.

Want to know how it really works? The [illustrated guide](#how-it-works-explained-simply) below explains it step by step in everyday language, with pictures. For the maths and code-level detail, see [ALGORITHM.md](ALGORITHM.md).

## Setup (once)

You need **Python 3.10 to 3.12**, a free program from [python.org](https://www.python.org/downloads/). On Windows, tick **"Add python.exe to PATH"** during installation.

| | Windows | Mac / Linux |
|---|---|---|
| Install everything | double-click `setup_windows.bat` | run `./setup_mac_linux.sh` |
| Open the app | double-click `start_app.bat` | run `./start_app.sh` |
| Webcam only | double-click `start_live.bat` | run `./start_live.sh` |

The first time it runs, the app downloads two small "brain" files (about 20 MB in total) into the `weights/` folder.

## Using it

The app opens in your web browser (at http://127.0.0.1:7860, which is your own computer, not a website).

1. **Add photos.** Type a cat's name, such as Mướp, drop in photos of her, and press **Save**. Repeat for Bò.
2. **My cats.** Look through the photos, remove bad ones, or rename or delete a cat.
3. **Train.** Press the button. A few seconds later you'll see a self-test score and the cat close-ups the app learned from.
4. **Test & Live.** Try a single photo, or press **Open live webcam window**.

In the webcam window: **Q** closes it, **S** saves a snapshot, and **+ / −** makes the app stricter or more relaxed about naming a cat.

What the labels mean:

- **Mướp 92%**: it's Mướp, and the app is 92% sure it's her rather than Bò.
- **Not sure**: it looks a bit like both cats, so the app won't guess.
- **Unknown**: it doesn't look like any of your cats (a neighbour's cat, for example).

## Tips for good results

- Use **15 to 30 photos per cat**, and mix them up: different angles, sitting and lying down, different rooms, daylight and lamp light.
- Add a few photos **taken with the webcam itself**, because webcam pictures look different from phone photos.
- Each photo should show **only that one cat**. If both cats are in a photo, the app uses the bigger one.
- If one of your cats keeps showing as **Unknown**, open `core.py` and change `UNKNOWN_MARGIN` from `0.05` to `0.08`.
- If your cats look very alike (for example, two black cats), add more photos and change `EMBEDDER_WEIGHTS` to `"yolo11m-cls.pt"` in `core.py`.

---

## How it works, explained simply

This guide follows one photo of Mướp through the whole app, from the moment the camera takes it to the moment her name appears. Numbers in square brackets, like [1], point to the [research papers](#references) where each idea comes from.

Every picture below was made by running this project's real "brains" on the photo, except the two marked *simulated*.

> **About the example photos.** Mướp is played by "Chelsea the cat", a photo released free for any use (CC0) by Stefan van der Walt and included with the scikit-image software [29]. **Bò is the same photo, recoloured** to look like a tuxedo cat, so the example has a second cat to compare. Real cats also differ in face shape, size and markings, so with your own photos the two cats are usually even easier to tell apart than in these pictures.

### Step 1. To a computer, a photo is just a grid of numbers

![Mướp's photo, a tiny 8×8 corner of it zoomed in, and the numbers behind those dots](docs/images/01_pixels.png)

Zoom into any digital photo far enough and you'll see it's made of tiny coloured squares called **pixels**, like tiles in a mosaic. Each pixel is stored as three numbers between 0 and 255: how much red, green and blue light it has. Mướp's photo is 451 × 300 pixels, so it's really **405,900 numbers** [1].

The patch above sits at the edge of her eye: the red numbers fall from about 140 (orange fur) to about 20 (the dark pupil).

That's all the computer ever receives. It doesn't "see" a cat; it sees a long list of numbers. The whole challenge is finding a recipe that turns those numbers into the answer "this is Mướp".

### Step 2. Spotting simple patterns with a tiny "pattern finder"

![A 3×3 pattern finder slides over the photo; whiskers, eye outlines and the nose light up](docs/images/02_convolution.png)

A **pattern finder** (experts call it a *filter*) is a tiny 3 × 3 grid of numbers. Imagine sliding a small stencil over the photo, one position at a time. At each spot, the finder checks the 9 pixels under it: are they dark on the left and bright on the right?

- Where the photo is plain, the answer is "no" and the result stays dark.
- Where the brightness suddenly changes, such as along a whisker or the rim of an eye, the answer is "yes" and the result **glows**.

The middle picture is the result: one simple pattern finder has turned the photo into a sketch of all its **up-down edges**. Turn the finder sideways and it finds side-to-side edges instead (right).

This sliding process is called **convolution**, and a program built from many layers of these finders is a **convolutional neural network**, or CNN [2]. The idea is like an assembly line:

- the first layer finds edges and colour patches,
- the next layer looks at *those* results and finds corners, stripes and curves,
- deeper layers combine those into fur patterns, eyes and ears.

### Step 3. How the computer learns: practice and feedback

The pattern finder in Step 2 was written by hand. The network this app uses has about **6.7 million** of these little numbers, which experts call *weights*; here we'll call them **settings**. Nobody sets them by hand. The network **learns** them by practising on examples, a bit like a child learning animals from flashcards [4]:

```mermaid
flowchart LR
    A["Show a photo<br/>and the right answer"] --> B["The network<br/>makes a guess"]
    B --> C["Measure how<br/>wrong it was"]
    C --> D["Work out which settings<br/>caused the mistake"]
    D --> E["Nudge every setting<br/>a tiny bit"]
    E --> A
```

1. **Guess.** Show the network a photo. It guesses, for example "70% tabby cat".
2. **Check.** Compare the guess with the right answer and give it a "mistake score". A bad guess gets a high score.
3. **Find the blame.** A clever bit of maths called **backpropagation** [3] works out, for every one of the millions of settings, whether turning it up or down would have made the mistake smaller.
4. **Adjust.** Every setting moves a tiny step in the helpful direction. Then repeat with the next photo, millions of times.

![Simulated: each practice round walks downhill until mistakes are small](docs/images/03_gradient_descent.png)

This *simulated* picture shows the idea with just 2 settings, so it can be drawn on paper. Think of the coloured map as a hilly landscape where height means "number of mistakes". The network starts at a random spot (top left) and, at each practice round, takes a small step downhill. The right-hand chart shows the mistakes shrinking fast at first, then levelling off. Experts call this **gradient descent** [1]. A real network does exactly the same thing, just with millions of settings instead of 2.

The network in this app practised on **ImageNet**, a famous collection of 1.28 million labelled photos of 1,000 kinds of things, including many kinds of cats [5]. Here are the 32 pattern finders its first layer ended up with:

![The 32 tiny 3×3 pattern finders the network taught itself](docs/images/04_learned_filters.png)

Nobody designed these. Through practice, the network discovered on its own that looking for **colour contrasts** (green next to purple, orange next to blue) and **edges in different directions** is a good first step, much like the hand-made finder in Step 2. Researchers saw the same thing happen in the network that started the deep-learning boom in 2012 [6]. That is what "learning patterns" means: the network keeps adjusting its pattern finders until they react to whatever helps it give the right answer.

### Step 4. Layers build big ideas from small ones

![What each layer of the network notices in Mướp's photo; bright means a strong reaction](docs/images/05_feature_maps.png)

These are the network's real "reactions" to Mướp's photo, layer by layer (bright = strong reaction). Researchers first made pictures like this to see what networks pay attention to [7].

| Layer | What it notices |
|---|---|
| 1 | Still looks like the photo: outlines of eyes, nose and whiskers |
| 3 | Textures: fur stripes, whisker lines, the dark rings round the eyes |
| 5 | Bigger parts: patches over the eyes and nose. The photo is no longer recognisable to us |
| 7 and 10 | Big, abstract ideas such as "cat face here" or "striped fur", each covering a large area |

As the photo moves through the layers it gets smaller (from 112 × 112 dots down to 7 × 7) but the network keeps more and more "notes" about it (from 32 kinds of reaction up to 512). It is trading **where** things are for **what** they are.

If you let the network finish its job, its final answer for this photo is: **Egyptian cat 61%, tiger cat 30%, tabby 8%**, all ImageNet's names for kinds of striped cat. That is impressive, but it isn't what we need: we want "Mướp or Bò?", not "what breed?". Step 6 shows how the app borrows the network's notes instead.

### Step 5. Finding the cat in the picture (YOLO)

Before the app can tell Mướp from Bò, it needs to know **where** the cat is. That's the job of a second network called **YOLO**, short for "You Only Look Once" [8].

#### The big idea

Older detectors worked like a slow security guard: first list about 2,000 places where something *might* be, then check each place one by one [9]. YOLO looks at the whole picture **once** and answers everything in one go, which makes it fast enough for live video [8].

![The photo squared off and cut into a grid; each square's "I see a cat" score; 11 rough guesses cleaned up into one box](docs/images/06_yolo_grid_nms.png)

**Left: the grid.** YOLO fits the photo into a 640 × 640 square (the grey bars are padding) and divides it into a grid. Picture a team of spotters, each responsible for one square.

**Middle: every spotter votes.** Each square answers two questions at once:

1. "Is there an object centred in my square, and what kind is it?" It gives a score for each of 80 kinds of things: cat, dog, person, chair and so on.
2. "If so, how far are its left, top, right and bottom edges from my centre?"

Here the squares around the middle of Mướp's face are the most confident, up to **0.85** for "cat". Squares on the background say "nothing here".

**Right: tidying up.** **11** squares think they see a cat, and each draws its own slightly different box (white lines). A clean-up step called **non-maximum suppression** [17] keeps the most confident box and throws away the others that overlap it, like removing duplicate votes. Result: **one box, "cat 0.85"**.

YOLO actually uses **three grids** at once: fine squares for small, faraway cats and big squares for cats that fill the frame [11]. Mướp fills this photo, so only the big-square grid responds. Inside, YOLO also passes information between the three grids, so each one knows both the fine detail and the bigger picture [12, 13].

#### How YOLO learned to spot cats

YOLO practised in the same "guess, check, adjust" way as Step 3, on **COCO**, a collection of about 118,000 everyday photos in which people had drawn boxes around 80 kinds of objects [10]. For every object in a practice photo:

- the few squares nearest its centre are made responsible for it [16],
- it gets marked down for boxes in the wrong place or the wrong shape [15], for fuzzy edges [14], and for naming the wrong kind of object,
- squares with nothing in them learn to say "nothing here".

#### A short history of YOLO

| Version | Year | What changed, in plain words |
|---|---|---|
| YOLO (v1) | 2016 | The first "look once" detector: fast, but rough with small objects [8] |
| YOLOv3 | 2018 | Three grid sizes, so it finds small and large objects [11] |
| YOLOv8 | 2023 | Simpler: each square just measures distances to the edges [19] |
| YOLOv10 | 2024 | Learned to give only one box per object, so the clean-up step isn't needed [18] |
| YOLO11 | 2024 | The version used in this app [19] |
| YOLO26 | 2025–26 | Drops the clean-up step and some extra maths, which makes it easier to run on small devices [20] |

### Step 6. A "description card" for each cat

![The 512-number description cards of two Mướp photos and one Bò photo](docs/images/07_fingerprints.png)

The app cuts out the box around the cat and sends it through the network from Step 4, but **stops one step before the end**. Instead of the breed answer, it takes the network's 512 final "notes" and averages each one into a single number [23]. The result is a list of **512 numbers**: a description card, or **fingerprint**, for that photo.

Each bar in the picture is one of those numbers. Most stay near zero; a few dozen light up, and **which ones light up** describes the cat:

- Two different photos of Mướp light up almost the same bars. They are **0.973** alike (1.0 would mean identical).
- Bò lights up some of the same bars, because she's also a cat, but not all of them. Bars 107 and 471, for example, are strong for orange, stripy Mướp and weak for Bò, while bars 39 and 69 are strong for Bò. Mướp and Bò are only **0.872** alike.

Borrowing a network's notes like this, instead of training a new network from scratch, is a well-studied shortcut. Researchers have shown that these "off-the-shelf" notes work remarkably well for new recognition tasks [21, 22]. That's why the app needs only a few photos of each cat.

### Step 7. Telling Mướp from Bò

When you press **Train**, the app makes a description card for every photo of every cat (here, 20 photos each) and saves them. Comparing every card with every other card shows the pattern the app relies on:

![How alike every photo is to every other photo: two bright squares for same-cat pairs](docs/images/09_similarity_matrix.png)

Each little square compares two photos: the brighter it is, the more alike they are. The two bright blocks are "same cat" pairs, which average **0.976**. The darker blocks are Mướp-and-Bò pairs, which average **0.845**. That gap is what lets the app tell them apart.

To see it as a picture, the 512 numbers can be squashed onto a flat map, a standard trick called *principal component analysis* [25]. Each dot is one training photo:

![Map: Mướp's photos form one group, Bò's another; three new photos shown as stars](docs/images/08_fingerprint_map.png)

Mướp's photos gather on the left and Bò's on the right. When a new photo arrives (the stars), the app looks up the **3 most similar saved photos of each cat** and averages how alike they are. This "look at the nearest examples" method is one of the oldest and most trusted ideas in pattern recognition, called **k-nearest neighbours** [24].

| New photo | Alike to Mướp | Alike to Bò | Answer |
|---|---|---|---|
| A new photo of Mướp | 0.995 | 0.876 | **Mướp**, almost 100% sure |
| A new photo of Bò | 0.861 | 0.978 | **Bò**, almost 100% sure |
| A blurry photo, half Mướp and half Bò | 0.943 | 0.882 | **Mướp 95%**, but only just above Mướp's "Unknown" line of 0.926 |

The blurry photo lands between the two groups. It leans towards Mướp, so she gets the name, but it is only a little above the line where the app would say "Unknown". A bit more blur and it would refuse to guess, which is exactly what you want from an unclear picture.

### Step 8. Making the call: a name, "Not sure" or "Unknown"

The app runs two checks before it shows a name.

**Check 1: does it look like one of my cats at all?** When you press Train, the app measures how alike each cat's own photos usually are, and sets a minimum line for each cat: 0.926 for Mướp and 0.918 for Bò. If a new photo scores below that line for every cat, the answer is **Unknown**. This catches the neighbour's cat, a dog, or a cushion. Spotting "this is something I've never seen" is an active research topic, and simple score-based checks like this one are a standard starting point [28].

**Check 2: which of my cats is it, and how sure am I?** The two "alike" scores are often close, such as 0.94 and 0.92, so the app turns the gap into a percentage:

![How a small score gap turns into a percentage, for three settings](docs/images/10_softmax.png)

This uses a formula called **softmax** with a "temperature" knob [26]. A small gap of 0.02 already means 73% sure; a gap of 0.05 means about 92%. Turning the knob down makes the app more decisive; turning it up makes it more cautious. If the result is below **60%**, the app says **Not sure** instead of guessing.

These percentages are a helpful guide, not a guarantee: researchers have shown that the confidence numbers networks produce are often too high or too low, and need adjusting to match reality [27].

### Step 9. Live video: don't change your mind on one blink

![Simulated: single frames dip when Mướp turns her head, but the 8-frame average stays steady](docs/images/11_smoothing.png)

A webcam sends many pictures per second, and a few of them will be bad: Mướp turns her head, or she moves and the picture blurs. In this *simulated* example, the grey line (each frame on its own) drops below 60% several times. Taken one frame at a time, her label would keep flickering to "Not sure".

So the app keeps a short memory: it averages each cat's scores over the **last 8 frames** (orange line). One bad frame can't change the name any more, but if a different cat walks in, the name still changes within a second.

### Summary: who learned what

| Part | Learned from | What it knows |
|---|---|---|
| YOLO (Step 5) | 118,000 photos with boxes drawn on them [10] | Where objects are and what kind they are |
| The description network (Steps 2–4, 6) | 1.28 million labelled photos [5] | Which patterns tell things apart: fur, colour, faces |
| Your saved description cards (Step 7) | Your 15–30 photos of each cat | Where Mướp and Bò sit among those patterns |
| The decision rules (Steps 8–9) | Simple maths on the scores | When to name a cat, say "Not sure" or say "Unknown" |

The heavy learning (Steps 2–5) was done once, by researchers and by Ultralytics, the company behind YOLO, using millions of photos and powerful computers. Your part (Steps 6–9) is light and fast, because it only has to work out where *your* cats sit in a world of patterns the networks already understand.

### Words you might see

| Word | Plain meaning |
|---|---|
| Pixel | One tiny coloured dot in a photo |
| Filter / kernel | A tiny pattern finder that slides over the photo |
| Neural network | A program made of millions of adjustable settings, arranged in layers, that learns from examples |
| Weights | The network's adjustable settings |
| Training | Practising on examples and adjusting the settings to make fewer mistakes |
| CNN | A neural network built from layers of pattern finders, used for images |
| Embedding / fingerprint | The 512-number description card of a photo |
| Similarity | How alike two description cards are, from 0 to 1 (1 = identical) |
| Confidence | How sure the app is, as a percentage |

---

## Files

```
app.py          the app that opens in your browser (add photos, train, test)
live.py         the webcam window
core.py         the recognition logic, and all the settings you can change
ALGORITHM.md    the technical version of this guide, with formulas
docs/images/    the pictures used in this guide
data/cats/      your photos (one folder per cat), created when you add photos
```

## Troubleshooting

- **The webcam won't open.** Close other apps that use the camera (Zoom, Teams). If you have more than one camera, try `start_live.bat --camera 1`.
- **It's slow.** Use a smaller picture: `python live.py --width 640`. If you have an NVIDIA graphics card, the app can use it to run much faster.
- **A cat isn't found at all.** Make the app less strict about spotting cats: `python live.py --conf 0.25`. It works best when the whole cat is visible.

## Disclaimer

- **A learning project.** I built this while teaching myself computer vision. It is shared for learning and personal fun. It is not a finished product and hasn't been tested for reliability or safety.
- **No guarantee of accuracy.** The app can and will make mistakes: naming the wrong cat, missing a cat, or calling a cushion a cat. Don't rely on it for anything important, such as your pets' health or safety, or home security.
- **My explanations are a learner's explanations.** I've tried to explain each idea correctly and to point to the original research, but I simplify a lot and may have got details wrong. When in doubt, trust the [references](#references) over my wording, and corrections are very welcome.
- **The example cats are partly simulated.** "Mướp" is a free sample photo of a cat called Chelsea, and "Bò" is the same photo recoloured. Two charts are *simulated* and labelled as such. Results with real photos will differ.
- **Privacy.** Everything runs on your own computer and nothing is uploaded. Still, it uses a camera: only point it at people who know about it and agree, and follow the privacy rules where you live.
- **Third-party software and licences.** This project relies on open-source software, mainly [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed under **AGPL-3.0**, plus PyTorch, OpenCV, Gradio and NumPy. The pretrained models were made by Ultralytics and trained on public datasets (COCO and ImageNet). Check their licences before using this project or its models in anything you publish or sell. I'm not affiliated with Ultralytics or any of the researchers cited.
- **Use at your own risk.** This software is provided as is, without warranty of any kind.

## References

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
