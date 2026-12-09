"""
Friendly web interface (opens in your browser, runs 100% on your PC).

    python app.py

Tabs:  1 Add photos  ->  2 My cats  ->  3 Train  ->  4 Test & Live
"""
import subprocess
import sys
from pathlib import Path

import cv2
import gradio as gr

import core

brain = core.CatBrain()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def cats_summary() -> str:
    cats = core.list_cats()
    if not cats:
        return "_No cats yet. Add photos in tab **1**._"
    rows = "\n".join(f"| {c} | {len(core.list_photos(c))} |" for c in cats)
    status = ("✅ Model trained on: **" + ", ".join(brain.names) + "**") if brain.trained \
        else "⚠️ Not trained yet - go to tab **3**."
    return f"| Cat | Photos |\n|---|---|\n{rows}\n\n{status}"


def cat_choices():
    return gr.update(choices=core.list_cats())


def refresh_all():
    cats = core.list_cats()
    return (gr.update(choices=cats), gr.update(choices=cats, value=cats[0] if cats else None),
            cats_summary())


# --------------------------------------------------------------------------- #
# Tab 1 - add photos
# --------------------------------------------------------------------------- #
def preview_files(files):
    return [f for f in (files or [])]


def save_files(name, files):
    name = core.safe_name(name or "")
    if not name:
        raise gr.Error("Type (or pick) your cat's name first 🐱")
    if not files:
        raise gr.Error("Select some photos first.")
    added, skipped = core.add_photos(name, files)
    msg = f"✅ Added **{added}** photo(s) to **{name}**."
    if skipped:
        msg += f" Skipped {skipped} file(s) that weren't readable images."
    total = len(core.list_photos(name))
    if total < 10:
        msg += f"  \n💡 {name} has {total} photos - 15-30 varied photos work best."
    cats = core.list_cats()
    return (msg, None, [], gr.update(choices=cats, value=name),
            gr.update(choices=cats, value=name), cats_summary())


# --------------------------------------------------------------------------- #
# Tab 2 - manage
# --------------------------------------------------------------------------- #
def show_cat(cat):
    photos = core.list_photos(cat) if cat else []
    return [str(p) for p in photos], None, f"{len(photos)} photo(s)" if cat else ""


def on_select(evt: gr.SelectData, cat):
    photos = core.list_photos(cat) if cat else []
    if evt.index is None or evt.index >= len(photos):
        return None
    return str(photos[evt.index])


def remove_photo(cat, selected):
    if not selected:
        raise gr.Error("Click a photo in the gallery first.")
    core.delete_photo(selected)
    gallery, _, count = show_cat(cat)
    return gallery, None, count, cats_summary()


def remove_cat(cat):
    if not cat:                      # nothing picked, or user pressed Cancel
        return tuple(gr.skip() for _ in range(6))
    core.delete_cat(cat)
    cats = core.list_cats()
    new = cats[0] if cats else None
    gallery, sel, count = show_cat(new)
    return (gr.update(choices=cats, value=new), gr.update(choices=cats, value=new),
            gallery, sel, count, cats_summary())


def do_rename(cat, new_name):
    if not cat:
        raise gr.Error("Pick a cat first.")
    try:
        new = core.rename_cat(cat, new_name)
    except ValueError as e:
        raise gr.Error(str(e))
    cats = core.list_cats()
    gallery, sel, count = show_cat(new)
    return (gr.update(choices=cats, value=new), gr.update(choices=cats, value=new), "",
            gallery, sel, count, cats_summary() + "\n\n⚠️ Renamed - please **Train** again.")


# --------------------------------------------------------------------------- #
# Tab 3 - train
# --------------------------------------------------------------------------- #
def do_train(progress=gr.Progress()):
    try:
        report = brain.train(progress=progress)
    except ValueError as e:
        raise gr.Error(str(e))
    lines = ["### ✅ Training done\n", "| Cat | Photos | Cat found in photo |", "|---|---|---|"]
    tips = []
    for cat, r in report["cats"].items():
        lines.append(f"| {cat} | {r['photos']} | {r['cat_found']} |")
        if r["used_whole_image"]:
            tips.append(f"- **{cat}**: no cat box found in {len(r['used_whole_image'])} photo(s) "
                        "- the whole photo was used instead (fine for close-ups).")
        if r["photos"] < 10:
            tips.append(f"- **{cat}** has only {r['photos']} photos - add more for better results.")
    if report["accuracy"] is not None:
        acc = report["accuracy"] * 100
        lines.append(f"\n**Self-test accuracy: {acc:.0f}%** "
                     "(each photo guessed using only the other photos)")
        if acc < 85:
            tips.append("- Accuracy is low-ish: add more varied photos (angles, lighting, rooms).")
    else:
        tips.append("- Only one cat so far - add your second cat so the model can tell them apart.")
    if tips:
        lines += ["\n**Tips**", *tips]
    gallery = [(img, cat) for img, cat in report["crops"]]
    return "\n".join(lines), gallery, cats_summary()


# --------------------------------------------------------------------------- #
# Tab 4 - test
# --------------------------------------------------------------------------- #
def test_image(img_rgb, threshold):
    if img_rgb is None:
        return None, ""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    dets = brain.identify(bgr, threshold=threshold)
    out = cv2.cvtColor(core.draw(bgr, dets, brain.names), cv2.COLOR_BGR2RGB)
    if not dets:
        return out, "No cat found in this picture 🤔"
    lines = []
    for d in dets:
        if d.scores is not None:
            conf = brain.confidences(d.scores)
            detail = ", ".join(f"{n} {c * 100:.0f}%" for n, c in zip(brain.names, conf))
            lines.append(f"- **{d.name}** ({detail})")
        else:
            lines.append(f"- {d.name}")
    return out, "\n".join(lines)


live_proc = {"p": None}


def start_live(camera, threshold):
    p = live_proc["p"]
    if p is not None and p.poll() is None:
        return "Live window is already open (press Q in it to close)."
    script = Path(__file__).with_name("live.py")
    live_proc["p"] = subprocess.Popen([sys.executable, str(script), "--camera", str(int(camera)),
                                       "--threshold", str(threshold)], cwd=script.parent)
    return "🎥 Live window opening... (press **Q** in that window to close it)"


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
with gr.Blocks(title="Cat Detector") as demo:
    gr.Markdown("# 🐱 Cat Detector\nTeach your PC to recognise your cats, then watch it live on your webcam.")

    with gr.Tab("1 · Add photos"):
        gr.Markdown("Pick a name, select photos of **that one cat**, then press **Save**. "
                    "Repeat for each cat. Aim for 15-30 photos each: different angles, rooms and lighting.")
        with gr.Row():
            with gr.Column(scale=1):
                name_in = gr.Dropdown(label="Cat's name (type a new one or pick existing)",
                                      choices=core.list_cats(), allow_custom_value=True, value=None)
                files_in = gr.File(label="Photos", file_count="multiple", file_types=["image"])
                save_btn = gr.Button("💾 Save photos to this cat", variant="primary")
                save_msg = gr.Markdown()
            with gr.Column(scale=2):
                preview = gr.Gallery(label="Selected photos", columns=5, height=420)
        summary1 = gr.Markdown(cats_summary())

    with gr.Tab("2 · My cats"):
        with gr.Row():
            cat_pick = gr.Dropdown(label="Cat", choices=core.list_cats(),
                                   value=(core.list_cats() or [None])[0])
            count_md = gr.Markdown()
        gallery = gr.Gallery(label="Photos (click one to select it)", columns=6, height=460,
                             allow_preview=False)
        selected = gr.State(None)
        with gr.Row():
            del_photo_btn = gr.Button("🗑️ Remove selected photo")
            new_name = gr.Textbox(label="New name", scale=2)
            rename_btn = gr.Button("✏️ Rename cat")
            del_cat_btn = gr.Button("❌ Delete this cat", variant="stop")
        summary2 = gr.Markdown(cats_summary())

    with gr.Tab("3 · Train"):
        gr.Markdown("Press **Train** whenever you add, remove or rename photos. Takes a few seconds to a minute.")
        train_btn = gr.Button("🧠 Train", variant="primary", size="lg")
        with gr.Row():
            report_md = gr.Markdown()
            crops_gallery = gr.Gallery(label="What the model sees (cat crops)", columns=5, height=420)

    with gr.Tab("4 · Test & Live"):
        with gr.Row():
            threshold = gr.Slider(0.3, 0.99, value=core.UNKNOWN_THRESHOLD, step=0.05,
                                  label="Min. confidence to name a cat (higher = stricter, says 'Not sure' more)")
            camera = gr.Number(value=0, precision=0, label="Webcam number (0 = default)")
        with gr.Row():
            live_btn = gr.Button("🎥 Open live webcam window", variant="primary", size="lg")
            live_msg = gr.Markdown()
        gr.Markdown("**Or test a single photo / webcam snapshot:**")
        with gr.Row():
            test_in = gr.Image(label="Photo or snapshot", sources=["upload", "webcam", "clipboard"])
            test_out = gr.Image(label="Result")
        test_md = gr.Markdown()

    # ---- wiring ----
    files_in.change(preview_files, files_in, preview)
    save_btn.click(save_files, [name_in, files_in],
                   [save_msg, files_in, preview, name_in, cat_pick, summary1])

    cat_pick.change(show_cat, cat_pick, [gallery, selected, count_md])
    gallery.select(on_select, cat_pick, selected)
    del_photo_btn.click(remove_photo, [cat_pick, selected], [gallery, selected, count_md, summary2])
    del_cat_btn.click(remove_cat, cat_pick,
                      [cat_pick, name_in, gallery, selected, count_md, summary2],
                      js="(c) => (c && confirm('Delete ' + c + ' and all its photos?')) ? c : null")
    rename_btn.click(do_rename, [cat_pick, new_name],
                     [cat_pick, name_in, new_name, gallery, selected, count_md, summary2])

    train_btn.click(do_train, None, [report_md, crops_gallery, summary1])

    test_in.change(test_image, [test_in, threshold], [test_out, test_md])
    threshold.release(test_image, [test_in, threshold], [test_out, test_md])
    live_btn.click(start_live, [camera, threshold], live_msg)

    demo.load(show_cat, cat_pick, [gallery, selected, count_md])
    demo.load(lambda: (cats_summary(), cats_summary()), None, [summary1, summary2])


if __name__ == "__main__":
    print("Loading models...")
    _ = brain.detector, brain.embedder        # download/warm up before the UI opens
    demo.launch(inbrowser=True, theme=gr.themes.Soft())
