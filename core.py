"""
Core logic for the cat detector:
  1. Find cats in an image   -> YOLO11 object detector (pretrained on COCO, knows "cat")
  2. Turn each cat into a vector ("embedding") -> YOLO11 image classifier backbone
  3. Decide WHICH cat it is  -> compare the vector with the vectors of your training photos

Because step 3 only compares vectors, "training" takes seconds and works with
as few as 10-20 photos per cat. No GPU needed.
"""
from __future__ import annotations

import json
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# --------------------------------------------------------------------------- #
# Settings - tweak these if you like
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "cats"          # your photos: data/cats/<cat name>/*.jpg
MODEL_FILE = ROOT / "data" / "cat_model.npz"
WEIGHTS_DIR = ROOT / "weights"             # downloaded model weights live here

DETECTOR_WEIGHTS = "yolo11n.pt"            # small & fast. Try "yolo11s.pt" for better detection
EMBEDDER_WEIGHTS = "yolo11s-cls.pt"        # feature extractor. "yolo11m-cls.pt" = more accurate, slower

DETECT_CONFIDENCE = 0.35                   # min confidence to count something as a cat
DETECT_CLASSES = [15, 16]                  # COCO: 15 = cat, 16 = dog (cats are sometimes seen as dogs)
CROP_PADDING = 0.08                        # extra border around each cat crop
TOP_K = 3                                  # compare against the K most similar training photos
UNKNOWN_THRESHOLD = 0.60                   # confidence below this -> "Unknown"
TEMPERATURE = 0.02                         # how sharply similarity gaps turn into confidence
UNKNOWN_MARGIN = 0.05                      # bigger = fewer "Unknown" (raise if your own cats show as Unknown)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Colours (BGR) used when drawing boxes, one per cat
PALETTE = [(80, 175, 255), (255, 140, 60), (120, 220, 90), (200, 90, 220),
           (60, 200, 230), (230, 80, 120), (160, 160, 255), (90, 200, 170)]


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
def load_image(path: str | Path) -> np.ndarray | None:
    """Load any image as BGR, respecting phone-camera rotation (EXIF)."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def save_image(img_bgr: np.ndarray, path: Path) -> None:
    # cv2.imwrite fails on non-ASCII paths on Windows, so encode then write bytes.
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        path.write_bytes(buf.tobytes())


def safe_name(name: str) -> str:
    name = re.sub(r'[\\/:*?"<>|]+', "", (name or "")).strip().strip(".")
    return name[:40]


def color_for(name: str, names: list[str]) -> tuple[int, int, int]:
    if name in names:
        return PALETTE[names.index(name) % len(PALETTE)]
    return (150, 150, 150)


# --------------------------------------------------------------------------- #
# Photo library (data/cats/<name>/...)
# --------------------------------------------------------------------------- #
def list_cats() -> list[str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())


def list_photos(cat: str) -> list[Path]:
    folder = DATA_DIR / cat
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def add_photos(cat: str, files: list[str]) -> tuple[int, int]:
    """Copy photos into the cat's folder. Returns (added, skipped)."""
    cat = safe_name(cat)
    folder = DATA_DIR / cat
    folder.mkdir(parents=True, exist_ok=True)
    added = skipped = 0
    for f in files or []:
        img = load_image(f)
        if img is None:
            skipped += 1
            continue
        # keep files a reasonable size
        h, w = img.shape[:2]
        scale = 1600 / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        save_image(img, folder / f"{uuid.uuid4().hex[:10]}.jpg")
        added += 1
    return added, skipped


def delete_photo(path: str | Path) -> None:
    p = Path(path).resolve()
    if DATA_DIR.resolve() in p.parents and p.exists():
        p.unlink()


def delete_cat(cat: str) -> None:
    folder = (DATA_DIR / cat).resolve()
    if folder.parent == DATA_DIR.resolve() and folder.exists():
        shutil.rmtree(folder)


def rename_cat(old: str, new: str) -> str:
    new = safe_name(new)
    if not new:
        raise ValueError("Please type a new name.")
    if (DATA_DIR / new).exists():
        raise ValueError(f"A cat called '{new}' already exists.")
    (DATA_DIR / old).rename(DATA_DIR / new)
    return new


# --------------------------------------------------------------------------- #
# The "brain"
# --------------------------------------------------------------------------- #
@dataclass
class Detection:
    box: tuple[int, int, int, int]   # x1, y1, x2, y2
    det_conf: float
    name: str = "?"
    score: float = 0.0               # confidence it's that cat (0..1)
    scores: np.ndarray | None = None # raw similarity to every cat


class CatBrain:
    def __init__(self):
        self._detector = None
        self._embedder = None
        self.names: list[str] = []
        self.embeddings: np.ndarray | None = None   # (N, D), L2-normalised
        self.labels: np.ndarray | None = None       # (N,) index into names
        self.floors: np.ndarray | None = None       # per-cat min similarity seen in training
        self.load_model()

    # ---- models (downloaded automatically on first use, ~20 MB) ----
    def _yolo(self, weights: str):
        from ultralytics import YOLO
        WEIGHTS_DIR.mkdir(exist_ok=True)
        local = WEIGHTS_DIR / weights
        if local.exists():
            return YOLO(str(local))
        model = YOLO(weights)                     # downloads into the current folder
        downloaded = Path(weights)
        if downloaded.exists():
            shutil.move(str(downloaded), local)
            return YOLO(str(local))
        return model

    @property
    def detector(self):
        if self._detector is None:
            self._detector = self._yolo(DETECTOR_WEIGHTS)
        return self._detector

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = self._yolo(EMBEDDER_WEIGHTS)
        return self._embedder

    # ---- steps ----
    def detect(self, img: np.ndarray, conf: float = DETECT_CONFIDENCE) -> list[Detection]:
        res = self.detector.predict(img, conf=conf, classes=DETECT_CLASSES, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            out.append(Detection((x1, y1, x2, y2), float(b.conf[0])))
        # drop near-duplicate boxes (same cat detected as both cat and dog)
        out.sort(key=lambda d: -d.det_conf)
        kept: list[Detection] = []
        for d in out:
            if all(iou(d.box, k.box) < 0.6 for k in kept):
                kept.append(d)
        return kept

    @staticmethod
    def crop(img: np.ndarray, box, pad: float = CROP_PADDING) -> np.ndarray:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = box
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
        return img[y1:y2, x1:x2]

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 1), dtype=np.float32)
        vecs = self.embedder.embed(crops, verbose=False)
        arr = np.stack([v.detach().cpu().numpy().astype(np.float32) for v in vecs])
        return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)

    # ---- training ----
    def train(self, progress=None) -> dict:
        """Build the cat model from data/cats. Returns a report dict."""
        cats = [c for c in list_cats() if list_photos(c)]
        if len(cats) < 1:
            raise ValueError("Add some photos first (at least one cat).")

        all_vecs, all_labels, groups = [], [], []
        crops_preview: list[tuple[np.ndarray, str]] = []
        per_cat = {c: {"photos": 0, "cat_found": 0, "used_whole_image": []} for c in cats}
        total = sum(len(list_photos(c)) for c in cats)
        done = 0

        for ci, cat in enumerate(cats):
            for photo in list_photos(cat):
                done += 1
                if progress:
                    progress(done / total, desc=f"{cat}: {photo.name}")
                img = load_image(photo)
                if img is None:
                    continue
                per_cat[cat]["photos"] += 1
                dets = self.detect(img, conf=0.25)
                if dets:
                    # the biggest cat in the photo is assumed to be this cat
                    d = max(dets, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))
                    crop = self.crop(img, d.box)
                    per_cat[cat]["cat_found"] += 1
                else:
                    crop = img  # close-ups often aren't detected: use the whole photo
                    per_cat[cat]["used_whole_image"].append(photo.name)
                # original + mirrored version = free extra training data
                vecs = self.embed([crop, cv2.flip(crop, 1)])
                all_vecs.append(vecs)
                all_labels += [ci, ci]
                groups += [str(photo), str(photo)]
                crops_preview.append((cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), cat))

        self.names = cats
        self.embeddings = np.concatenate(all_vecs)
        self.labels = np.array(all_labels)
        self.save_model()

        accuracy = self._self_test(np.array(groups))
        self.save_model()
        return {"cats": per_cat, "accuracy": accuracy, "crops": crops_preview}

    def _self_test(self, groups: np.ndarray) -> float | None:
        """Leave-one-photo-out check: classify every photo using only the OTHER photos.
        Also learns, per cat, how similar a genuine new photo of that cat usually is
        (used to say "Unknown" for strange cats / other animals)."""
        correct = total = 0
        own = [[] for _ in self.names]
        for g in np.unique(groups):
            mask = groups == g
            idx = np.where(mask)[0][0]
            scores = self._class_scores(self.embeddings[idx:idx + 1],
                                        self.embeddings[~mask], self.labels[~mask])[0]
            lab = self.labels[idx]
            correct += int(np.argmax(scores) == lab)
            total += 1
            if scores[lab] > 0:
                own[lab].append(scores[lab])
        self.floors = np.array([np.percentile(o, 5) - UNKNOWN_MARGIN if len(o) >= 3 else 0.0
                                for o in own], dtype=np.float32)
        return correct / max(total, 1) if len(self.names) > 1 else None

    # ---- classification ----
    def _class_scores(self, q: np.ndarray, emb: np.ndarray, labels: np.ndarray) -> np.ndarray:
        sims = q @ emb.T                                  # cosine similarity
        out = np.zeros((len(q), len(self.names)), dtype=np.float32)
        for ci in range(len(self.names)):
            s = sims[:, labels == ci]
            if s.shape[1] == 0:
                continue
            k = min(TOP_K, s.shape[1])
            out[:, ci] = np.sort(s, axis=1)[:, -k:].mean(axis=1)
        return out

    @property
    def trained(self) -> bool:
        return self.embeddings is not None and len(self.names) > 0

    def identify(self, img: np.ndarray, conf: float = DETECT_CONFIDENCE,
                 threshold: float = UNKNOWN_THRESHOLD) -> list[Detection]:
        dets = self.detect(img, conf)
        if not dets or not self.trained:
            for d in dets:
                d.name = "cat (not trained)"
            return dets
        vecs = self.embed([self.crop(img, d.box) for d in dets])
        scores = self._class_scores(vecs, self.embeddings, self.labels)
        for d, s in zip(dets, scores):
            d.scores = s
            d.name, d.score = self.decide(s, threshold)
        return dets

    def confidences(self, scores: np.ndarray) -> np.ndarray:
        """Turn raw similarities into 'which of my cats is it' percentages (sum to 1)."""
        z = (scores - scores.max()) / TEMPERATURE
        e = np.exp(z)
        return e / e.sum()

    def decide(self, scores: np.ndarray, threshold: float = UNKNOWN_THRESHOLD) -> tuple[str, float]:
        conf = self.confidences(scores)
        best = int(np.argmax(conf))
        too_different = self.floors is not None and scores[best] < self.floors[best]
        if too_different:
            return "Unknown", 0.0
        if conf[best] < threshold:
            return "Not sure", float(conf[best])
        return self.names[best], float(conf[best])

    # ---- persistence ----
    def save_model(self):
        MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(MODEL_FILE, embeddings=self.embeddings, labels=self.labels,
                 floors=self.floors if self.floors is not None else np.zeros(0),
                 names=json.dumps(self.names))

    def load_model(self) -> bool:
        if not MODEL_FILE.exists():
            return False
        d = np.load(MODEL_FILE)
        self.embeddings, self.labels = d["embeddings"], d["labels"]
        self.names = json.loads(str(d["names"]))
        fl = d["floors"] if "floors" in d.files else np.zeros(0)
        self.floors = fl if len(fl) == len(self.names) else None
        return True


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


_FONT_CACHE: dict = {}


def _font(size: int):
    from PIL import ImageFont
    if size not in _FONT_CACHE:
        for f in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf",
                  "/System/Library/Fonts/Supplemental/Arial.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            try:
                _FONT_CACHE[size] = ImageFont.truetype(f, size)
                break
            except OSError:
                continue
        else:
            _FONT_CACHE[size] = ImageFont.load_default(size=size)
    return _FONT_CACHE[size]


def draw(img: np.ndarray, dets: list[Detection], names: list[str]) -> np.ndarray:
    """Draw boxes + names. Uses Pillow for text so accented names render correctly."""
    from PIL import ImageDraw
    out = img.copy()
    thick = max(2, round(max(img.shape[:2]) / 400))
    for d in dets:
        cv2.rectangle(out, d.box[:2], d.box[2:], color_for(d.name, names), thick)
    if not dets:
        return out
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    font = _font(max(16, round(max(img.shape[:2]) / 38)))
    for d in dets:
        x1, y1 = d.box[:2]
        b, g, r = color_for(d.name, names)
        label = f"{d.name}  {d.score * 100:.0f}%" if d.score else d.name
        l, t, rr, bb = dr.textbbox((0, 0), label, font=font)
        tw, th = rr - l, bb - t
        ty = y1 - th - 10 if y1 - th - 10 > 0 else y1 + thick
        dr.rectangle((x1, ty, x1 + tw + 12, ty + th + 10), fill=(r, g, b))
        dr.text((x1 + 6 - l, ty + 5 - t), label, font=font, fill=(20, 20, 20))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
