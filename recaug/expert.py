"""Blinded expert-rating packet."""
from __future__ import annotations

import random
from pathlib import Path

from .utils import atomic_write_text, log, rmtree, seed32
from .context import Ctx
from .data import _write_csv, split_path
from .jobs_common import _targets_from_split
from .jobs_lora import _load_train_image
from .plan import Plan


def expert_packet(ctx: Ctx, plan: Plan, main_gen: str) -> None:
    cfg = ctx.cfg
    G = cfg["generations"]
    B = cfg["budget"]
    out = ctx.results / "expert_packet"
    key_dir = ctx.results / "expert_packet_KEY"
    if (key_dir / "KEY.csv").exists():
        return
    rmtree(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)
    info = plan.ds_info["plantdoc"]
    rows = _targets_from_split(split_path(ctx, "plantdoc", 0), ctx.data)
    rng = random.Random(seed32(cfg["seed"], "expert"))
    k = 6
    items = []
    syn_map = {(r["chain"], r["generation"]): r["sample"] for r in plan.syn_rows
               if r["ds"] == "plantdoc" and r["r"] == 0 and r["gen"] == main_gen}
    sources = [("real", None)] + [(f"A_gen{n}", syn_map.get(("gs", n))) for n in sorted({1, (G + 1) // 2, G})] \
        + [(f"B_gen{G}", syn_map.get((f"ga{B}", G)))]
    for t, cls in enumerate(info["targets"]):
        real = [r for r in rows if r["class"] == cls and r["split"] == "test"]
        rng.shuffle(real)
        for src, sid in sources:
            if src == "real":
                for r in real[:k]:
                    items.append((r["path"], cls, "real"))
            elif sid:
                d = Path(plan.jobs[sid]["out"]) / "img"
                for i in rng.sample(range(cfg["n_per_class"]), min(k, cfg["n_per_class"])):
                    p = d / f"c{t}_{i:04d}.png"
                    if p.exists():
                        items.append((str(p), cls, src))
    rng.shuffle(items)
    key, form = [], []
    for n, (pth, cls, src) in enumerate(items, 1):
        code = f"IMG_{n:03d}"
        im = _load_train_image(pth, 512)
        im.save(out / "images" / f"{code}.png")
        key.append({"image": code, "true_class": cls, "source": src})
        form.append({"image": code, "disease_you_see": "", "symptoms_realistic_1to5": "",
                     "real_or_synthetic": "", "comments": ""})
    _write_csv(out / "rating_form.csv", form, list(form[0].keys()))
    _write_csv(key_dir / "KEY.csv", key, list(key[0].keys()))
    atomic_write_text(out / "INSTRUCTIONS.txt", "\n".join([
        "Thank you for rating these leaf images.",
        "",
        "Some images are real photographs and some were made by an image-generation model.",
        "Please do not try to find out which is which from file names or dates; rate only what you see.",
        "",
        "For each image in the images/ folder, fill one row in rating_form.csv:",
        "  disease_you_see         - one of the names below, or 'unclear'",
        "  symptoms_realistic_1to5 - 1 = not realistic at all, 5 = fully realistic disease symptoms",
        "  real_or_synthetic       - 'real', 'synthetic' or 'unsure'",
        "  comments                - optional",
        "",
        "Possible diseases:"] + [f"  - {c}" for c in info["targets"]]))
    log(f"   expert packet: {len(items)} blinded images")
