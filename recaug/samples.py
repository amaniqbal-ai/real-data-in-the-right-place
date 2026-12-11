"""Sample sheets: PDF with generated images of every screened model."""
from __future__ import annotations

import os
import random
import subprocess
import time
from pathlib import Path

from .utils import die, human, log, read_json, warn
from .context import Ctx
from .data import _read_csv, split_path
from .jobs_common import _targets_from_split
from .jobs_lora import _load_train_image
from .upload import rclone_setup


def _pdf_fonts():
    from PIL import ImageFont
    def f(names, size):
        for n in names:
            try:
                return ImageFont.truetype(n, size)
            except Exception:
                pass
        try:
            return ImageFont.load_default(size=size)
        except Exception:
            return ImageFont.load_default()
    reg = ["times.ttf", "Times New Roman.ttf", "DejaVuSerif.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]
    bold = ["timesbd.ttf", "Times New Roman Bold.ttf", "DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"]
    k = _PdfPage.S
    return {"t": f(reg, int(30 * k)), "h": f(reg, int(27 * k)), "b": f(bold, int(26 * k)), "s": f(reg, int(21 * k)),
            "big": f(bold, int(46 * k)), "cap": f(reg, int(28 * k))}


class _PdfPage:
    """One A4 landscape page (300 dpi) in a LaTeX-like figure style."""
    S = 1.5                                   # scale factor vs. the 200-dpi layout
    W, H, M = 3508, 2480, 135

    def __init__(self, fonts):
        from PIL import Image, ImageDraw
        self.im = Image.new("RGB", (self.W, self.H), "white")
        self.d = ImageDraw.Draw(self.im)
        self.F = fonts

    def text(self, xy, t, font="t", fill="black", anchor="la"):
        self.d.text(xy, t, font=self.F[font], fill=fill, anchor=anchor)

    def rule(self, y, w=3):
        self.d.line([(self.M, y), (self.W - self.M, y)], fill="black", width=int(w * self.S))

    def thumb(self, img, x, y, size, frame=True):
        from PIL import Image
        pad = int(6 * self.S)
        if frame:
            self.d.rectangle([x, y, x + size + 2 * pad, y + size + 2 * pad], outline="black", width=3)
        self.im.paste(img.resize((size, size), Image.LANCZOS), (x + pad, y + pad))

    def grid(self, title_cols, rows, caption, label_w=330):
        """rows: list of (label, [PIL images or None]); one header per column."""
        S = self.S
        label_w = int(label_w * S)
        n = len(title_cols)
        top = int(120 * S)
        avail_w = self.W - 2 * self.M - label_w
        cell = min(avail_w // n, (self.H - top - int(260 * S)) // max(1, len(rows)))
        size = cell - int(26 * S)
        x0 = self.M + label_w + max(0, (avail_w - n * cell) // 2)
        self.rule(top, 4)
        for k, t in enumerate(title_cols):
            self.text((x0 + k * cell + cell // 2, top + int(38 * S)), t, "h", anchor="mm")
        self.rule(top + int(72 * S), 2)
        y = top + int(88 * S)
        for label, imgs in rows:
            parts = label.split("\n")
            for i, p in enumerate(parts):
                self.text((self.M + 10, y + cell - int(40 * S) - (len(parts) - 1 - i) * int(32 * S)), p, "b",
                          anchor="ls")
            for k, img in enumerate(imgs):
                if img is not None:
                    self.thumb(img, x0 + k * cell + (cell - size - int(12 * S)) // 2, y, size)
            y += cell
        self.rule(y + 4, 4)
        self.text((self.W // 2, y + int(60 * S)), caption, "cap", anchor="mm")


def make_samples_pdf(ctx: Ctx, per_class: int = 10) -> Path:
    """PDF: cover + overview + one page per model (5 diseases x 10 synthetic images = 50) + recursion pages if any."""
    from PIL import Image
    cfg = ctx.cfg
    info = read_json(ctx.data / "plantdoc" / "READY.json", {})
    targets = info.get("targets") or cfg["plantdoc_targets"]
    split = split_path(ctx, "plantdoc", 0)
    if not split.exists():
        die("No split found yet: run run.py first (stage 1).")
    rows = _targets_from_split(split, ctx.data)
    screen = {}
    sc = ctx.results / "tables" / "generator_screening.csv"
    if sc.exists():
        screen = {r["generator"]: r for r in _read_csv(sc)}
    cands = {c["name"]: c for c in cfg["generator_candidates"]}
    models = [m for m in cands if (ctx.jobs / "pd" / "r0" / m / "root" / "S1" / "img").is_dir()]
    if not models:
        die("No generated images found. Stage 1 (screening) has to finish first.")
    order = sorted(models, key=lambda m: float(screen.get(m, {}).get("score") or 99))
    F = _pdf_fonts()
    rng = random.Random(7)
    pick = sorted(rng.sample(range(cfg["n_per_class"]), min(per_class, cfg["n_per_class"])))
    short = lambda c: c.replace(" leaf", "").replace("leaf ", "").replace("  ", " ").strip()

    def load(p):
        try:
            return _load_train_image(p, 512)
        except Exception:
            return Image.new("RGB", (512, 512), (210, 210, 210))

    real = {}
    for t, cls in enumerate(targets):
        cand = sorted([r for r in rows if r["class"] == cls and 0 <= r["seed_rank"] < cfg["budget"]],
                      key=lambda r: r["seed_rank"])
        real[t] = [load(r["path"]) for r in cand[:2]]

    def wrap(label, width=17):
        words, lines, cur = label.split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > width and cur:
                lines.append(cur); cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
        return "\n".join(lines)

    pages = []
    # ---- cover
    p = _PdfPage(F)
    S = _PdfPage.S
    p.text((p.M, int(140 * S)), "Generated rare-disease images - stage 1 screening", "big")
    p.text((p.M, int(210 * S)), f"{time.strftime('%d %B %Y')}  |  PlantDoc, replicate 0  |  each model fine-tuned (LoRA) "
                       f"on {cfg['budget']} real photos per disease", "t")
    p.rule(int(270 * S), 3)
    hdr = ["Rank", "Model", "Hugging Face repository", "Recall gain", "KID (DINOv2)", "Near-copies", "Selected"]
    xs = [p.M + int(v * S) for v in (0, 110, 330, 1270, 1500, 1760, 1990)]
    for x, h in zip(xs, hdr):
        p.text((x, int(300 * S)), h, "b")
    p.rule(int(345 * S), 2)
    y = int(370 * S)
    for k, m in enumerate(order, 1):
        r = screen.get(m, {})
        repo = r.get("repo") or str(cands[m]["repo"])
        if repo.startswith("["):
            repo = repo.split("'")[1] + " (or mirror)"
        vals = [str(k), m, repo[:52],
                f"{float(r['recall_gain']):+.3f}" if r.get("recall_gain") else "-",
                f"{float(r['kid_dino']):.1f}" if r.get("kid_dino") else "-",
                f"{100 * float(r['copy_rate']):.1f}%" if r.get("copy_rate") else "-",
                "yes" if r.get("selected") == "True" else ""]
        for x, v in zip(xs, vals):
            p.text((x, y), v, "t")
        y += int(52 * S)
    p.rule(y + 5, 3)
    notes = [
        f"Baseline (validation, {cfg['budget']} real photos per disease, ResNet-50): recall "
        f"{float(next(iter(screen.values()))['val_recall_baseline']):.3f}." if screen else "",
        "Recall gain: change in rare-class recall on the validation split when 70 synthetic images per disease are added.",
        "KID: distance of the synthetic images from real photos (lower = more realistic). Near-copies: share of synthetic images "
        "almost identical to a training photo.",
        f"Pages 3-{2 + 2 * len(models)}: 50 synthetic images per model (5 diseases x 10, on 2 pages). The first column of "
        f"each row is a REAL training photo for comparison;",
        "the synthetic images are generated from the disease name (text-to-image), not edited from that photo.",
    ]
    yy = y + int(70 * S)
    for n in notes:
        if n:
            p.text((p.M, yy), n, "s"); yy += int(38 * S)
    pages.append(p.im)

    # ---- overview: one row per disease, 1 real + 1 image per model
    p = _PdfPage(F)
    cols = ["Real"] + order
    rws = [(wrap(short(cls)), [real[t][0]] + [load(ctx.jobs / "pd" / "r0" / m / "root" / "S1" / "img" /
                                                   f"c{t}_{pick[0]:04d}.png") for m in order])
           for t, cls in enumerate(targets)]
    p.grid(cols, rws, "Figure 1: The same disease from every screened model (models ordered by screening rank).")
    pages.append(p.im)

    # ---- one page per model: 5 diseases x 10 synthetic images
    half = (len(pick) + 1) // 2
    for fi, m in enumerate(order, 2):
        d = ctx.jobs / "pd" / "r0" / m / "root" / "S1" / "img"
        r = screen.get(m, {})
        extra = (f" Recall gain {float(r['recall_gain']):+.3f}, KID {float(r['kid_dino']):.1f}"
                 f"{', selected' if r.get('selected') == 'True' else ''}." if r.get("recall_gain") else "")
        for part, chunk in enumerate((pick[:half], pick[half:]), 1):
            if not chunk:
                continue
            p = _PdfPage(F)
            first = 1 + (part - 1) * half
            cols = ["Real"] + [f"Syn {first + k}" for k in range(len(chunk))]
            rws = [(wrap(short(cls)), [real[t][0]] + [load(d / f"c{t}_{i:04d}.png") for i in chunk])
                   for t, cls in enumerate(targets)]
            p.grid(cols, rws, f"Figure {fi} ({'ab'[part - 1]}): {m} - synthetic images {first}-{first + len(chunk) - 1} of "
                              f"{len(pick)} per disease.{extra}")
            pages.append(p.im)

    # ---- recursion pages (only after stage 2 has produced generations): Real, gen 1 ... gen G
    G = cfg["generations"]
    fig = len(order) + 2
    for m in order:
        for ch, nice in (("gs", "synthetic only (arm A)"), (f"ga{cfg['budget']}", f"{cfg['budget']} real anchors (arm B)")):
            dirs = [ctx.jobs / "pd" / "r0" / m / "root" / "S1" / "img"] + \
                   [ctx.jobs / "pd" / "r0" / m / ch / f"S{n}" / "img" for n in range(2, G + 1)]
            if not all(dd.is_dir() for dd in dirs[1:]) or len(dirs) < 2:
                continue
            p = _PdfPage(F)
            cols = ["Original"] + [f"Gen {n}" for n in range(1, G + 1)]
            rws = [(wrap(short(cls)), [real[t][0]] + [load(dd / f"c{t}_{pick[0]:04d}.png") for dd in dirs])
                   for t, cls in enumerate(targets)]
            p.grid(cols, rws, f"Figure {fig}: Recursive generations with {m}, generator trained on {nice}.")
            pages.append(p.im)
            fig += 1

    out = ctx.results / "samples_stage1"
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / "Generated_Samples_Report.pdf"
    tmp = pdf.with_name(pdf.name + ".tmp")
    pages[0].save(tmp, "PDF", resolution=300.0, save_all=True, append_images=pages[1:], quality=92)
    os.replace(tmp, pdf)
    log(f"   PDF written: {pdf} ({len(pages)} pages, {human(pdf.stat().st_size)})")
    return pdf


def show_samples_main(ctx: Ctx, notifier) -> None:
    log("=== Making the sample PDF (50 synthetic images per model) ===")
    pdf = make_samples_pdf(ctx)
    big = pdf.stat().st_size >= 14_000_000
    notifier.send("Sample PDF ready", f"{pdf.name}: {human(pdf.stat().st_size)}. " +
                  ("Too large for a phone notification: it is in Google Drive (samples_stage1), or ask for it on "
                   "messaging apps." if big else "Attached; it is also uploaded to Google Drive."),
                  3, "page_facing_up", file=None if big else pdf)
    try:
        exe, conf = rclone_setup(ctx)
        if exe:
            upc = ctx.cfg["upload"]
            dest = f"{upc['remote']}:{upc['folder']}/{ctx.cfg['run_name']}/samples_stage1/{pdf.name}"
            r = subprocess.run([exe, "--config", conf, "copyto", str(pdf), dest, "--retries", "5"],
                               capture_output=True, text=True, timeout=1800)
            log(f"   Drive: {'uploaded to ' + dest if r.returncode == 0 else 'upload failed: ' + r.stderr[-300:]}")
        else:
            log(f"   Drive upload skipped: {conf}")
    except Exception as e:
        warn(f"   Drive upload skipped: {e}")
    log(f"Done. The PDF is here: {pdf}")
