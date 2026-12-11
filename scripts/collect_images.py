"""
Collect only the synthetic images of a finished run into a few ZIP files, with a per-image index,
and optionally upload them to Google Drive. Read-only: nothing in work/jobs is changed.

Steps
  1. find every generated image set in work/jobs and check each PNG (damaged files are listed)
  2. IMAGE_COUNTS_<date>.zip (small): per-image index and counts
  3. SYNTHETIC_IMAGES_<date>_partXXofYY.zip (about 4 GB each, PNG files stored unchanged)
  4. upload the parts if rclone is configured and Drive has enough free space

Usage:  python scripts/collect_images.py [--part-gb 4] [--no-upload] [--counts-only]
Run it again after an interruption: finished parts are kept.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from recaug import cli as _cli                                    # noqa: E402
from recaug.context import Ctx                                    # noqa: E402
from recaug.notify import Notifier                                # noqa: E402
from recaug.tools import _chain_text                              # noqa: E402
from recaug.upload import rclone_setup                            # noqa: E402
from recaug.utils import die, human, log, read_json, set_log_file, warn  # noqa: E402


DS_LONG = {"pd": "plantdoc", "pv": "plantvillage"}
CHAIN_FOLDER = {"root": "gen1_shared"}


def png_info(p: Path):
    """(ok, width, height, bytes) - fast check: PNG signature, IHDR and IEND at the end."""
    try:
        size = p.stat().st_size
        if size < 100:
            return False, 0, 0, size
        with open(p, "rb") as f:
            head = f.read(24)
            f.seek(-12, 2)
            tail = f.read(12)
        if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR" or b"IEND" not in tail:
            return False, 0, 0, size
        return True, int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big"), size
    except Exception:
        return False, 0, 0, 0


def scan(ctx, cfg):
    targets = {}
    for ds in ("plantdoc", "plantvillage"):
        info = read_json(ctx.data / ds / "READY.json", {}) or {}
        targets[ds] = info.get("targets", [])
    repos = {}
    for c in cfg.get("generator_candidates", []):
        r = c["repo"]
        repos[c["name"]] = r[0] if isinstance(r, list) else r
    main_gens = set(cfg.get("force_generators") or [])
    sel = read_json(ctx.results / "selected_generators.json", None)
    if isinstance(sel, list):
        main_gens |= {s.get("name", s) if isinstance(s, dict) else s for s in sel}
    rows, bad, sets = [], [], []
    dirs = sorted(d for d in ctx.jobs.glob("*/r*/*/*/S*/img") if d.is_dir())
    log(f"   {len(dirs)} image folders found, checking every PNG ...")
    for k, d in enumerate(dirs, 1):
        dss, r, gen, chain, s = d.relative_to(ctx.jobs).parts[:5]
        ds = DS_LONG.get(dss, dss)
        g = int(s[1:]) if s[1:].isdigit() else s
        folder = (f"synthetic_images/{ds}/{gen}/{CHAIN_FOLDER.get(chain, chain)}/{r}/gen{g}")
        n_ok = 0
        for p in sorted(d.glob("*.png")):
            if ".tmp" in p.name:
                continue
            ok, w, h, size = png_info(p)
            if not ok:
                bad.append(str(p))
                continue
            try:
                t = int(p.stem.split("_")[0][1:])
            except ValueError:
                t = -1
            cls = targets.get(ds, [])[t] if 0 <= t < len(targets.get(ds, [])) else ""
            rows.append({"file": f"{folder}/{p.name}", "dataset": ds, "replicate": r, "generator": gen,
                         "generator_repo": repos.get(gen, ""), "in_main_study": int(gen in main_gens),
                         "chain": chain, "chain_meaning": _chain_text(chain), "generation": g,
                         "class_index": t, "class_name": cls, "width": w, "height": h, "bytes": size,
                         "_src": str(p)})
            n_ok += 1
        sets.append({"folder": folder, "dataset": ds, "replicate": r, "generator": gen, "chain": chain,
                     "generation": g, "n_images": n_ok})
        if k % 25 == 0:
            log(f"   checked {k}/{len(dirs)} folders ({len(rows)} images)")
    return rows, bad, sets, targets


def counts_text(rows, bad, sets, targets):
    tot = sum(r["bytes"] for r in rows)
    by = defaultdict(int)
    for r in rows:
        by[(r["dataset"], r["generator"], r["chain"])] += 1
    lines = ["SYNTHETIC IMAGES - COUNTS", "=" * 60,
             f"Total images: {len(rows):,}   ({human(tot)})",
             f"Image sets (folders): {len(sets)}",
             f"Damaged images skipped: {len(bad)}", ""]
    for key, name in (("dataset", "Per dataset"), ("generator", "Per generator"), ("chain", "Per chain"),
                      ("generation", "Per generation"), ("class_name", "Per disease class")):
        c = defaultdict(int)
        for r in rows:
            c[(r["dataset"], r[key]) if key == "class_name" else r[key]] += 1
        lines.append(name + ":")
        for k2 in sorted(c, key=str):
            lines.append(f"   {k2}: {c[k2]:,}")
        lines.append("")
    sizes = defaultdict(int)
    for r in rows:
        sizes[f"{r['width']}x{r['height']}"] += 1
    lines.append("Image sizes: " + ", ".join(f"{k} = {v:,}" for k, v in sorted(sizes.items())))
    lines.append("")
    lines.append("Per dataset / generator / chain:")
    for k2 in sorted(by):
        lines.append(f"   {k2[0]:13s} {k2[1]:7s} {k2[2]:6s} {by[k2]:>7,}")
    lines.append("")
    lines.append("Target classes (c0..c4 in the file names):")
    for ds, t in targets.items():
        lines.append(f"   {ds}: " + "; ".join(f"c{i} = {c}" for i, c in enumerate(t)))
    return "\n".join(lines) + "\n"


README = """SYNTHETIC IMAGES - recursive (self-consuming) diffusion augmentation of rare plant-disease classes
Authors: A. Sayyed, B. Jan, Q. Jan, A. Iqbal, H. Anwar (FAST-NUCES Peshawar), J. Ahmad (UAEU)

Folder layout
  synthetic_images/<dataset>/<generator>/<chain>/<replicate>/gen<n>/c<k>_<index>.png
  dataset    plantdoc | plantvillage
  generator  sd15 = Stable Diffusion 1.5, rv51 = Realistic Vision 5.1, sd21b = Stable Diffusion 2.1 base
             (ds8, sdxl, rvxl4, dsxl = screening only, generation 1, replicate r0)
  chain      gen1_shared = generation 1: LoRA trained on the real seed images (start of every chain)
             gs   = generator retrained on its own synthetic images only (arms A and C)
             ga30 = generator retrained on 30 real + synthetic images per class (arms B and D)
             ga5/ga10/ga20 = same with 5/10/20 real images (anchor sweep)
             nr   = no recursion: new samples from the generation-0 generator every time
             acc  = generator retrained on real + all earlier synthetic images (accumulate)
  replicate  r0, r1, r2 = three independent data splits
  c<k>       disease class k (names in image_index.csv and counts.txt)

image_index.csv has one row per image: dataset, replicate, generator, chain, generation, class,
width, height and file size. counts.txt has the totals.
Generation settings: LoRA rank 16, 1200 steps; DPM-Solver++ 25 steps, guidance 7.0; 100 images per
class and generation.
"""


def write_index(path: Path, rows):
    keys = [k for k in rows[0] if not k.startswith("_")]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def plan_parts(rows, part_bytes):
    # keep each image folder inside one part when possible
    groups = defaultdict(list)
    for r in rows:
        groups[r["file"].rsplit("/", 1)[0]].append(r)
    parts, cur, size = [], [], 0
    for folder in sorted(groups):
        g = groups[folder]
        gs = sum(r["bytes"] for r in g)
        if cur and size + gs > part_bytes:
            parts.append(cur)
            cur, size = [], 0
        cur += g
        size += gs
    if cur:
        parts.append(cur)
    return parts


def zip_ok(path: Path, n_expected: int) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return sum(1 for n in z.namelist() if n.endswith(".png")) == n_expected
    except Exception:
        return False


def rclone_free(exe, conf, remote):
    try:
        r = subprocess.run([exe, "--config", conf, "about", f"{remote}:", "--json"],
                           capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            free = json.loads(r.stdout).get("free")
            return int(free) if free is not None else None
    except Exception:
        pass
    return None


def rclone_copy(exe, conf, src: Path, dest: str, include=None, timeout=48 * 3600):
    cmd = [exe, "--config", conf, "copy", str(src), dest, "--transfers", "4", "--checkers", "8",
           "--retries", "10", "--low-level-retries", "30", "--drive-chunk-size", "128M",
           "--stats", "60s", "--stats-one-line", "-v"]
    if include:
        for i in include:
            cmd += ["--include", i]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode == 0, (r.stderr or "")[-400:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part-gb", type=float, default=4.0)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--counts-only", action="store_true")
    a = ap.parse_args()

    cfg = _cli.load_config()
    work = Path(cfg["work_dir"]) if cfg.get("work_dir") else ROOT / "work"
    ctx = Ctx(cfg, work, "main")
    (ctx.results / "logs").mkdir(parents=True, exist_ok=True)
    set_log_file(ctx.results / "logs" / "collect_images_log.txt")
    nt = Notifier(cfg)
    stamp = time.strftime("%Y-%m-%d")
    old = sorted((work / "export").glob("SYNTHETIC_IMAGES_*"))
    if old and old[-1].is_dir():                     # continue an interrupted run (also on another day)
        stamp = old[-1].name.replace("SYNTHETIC_IMAGES_", "")
    out = work / "export" / f"SYNTHETIC_IMAGES_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    try:
        log("=== COLLECT IMAGES (read-only) ===")
        nt.send("Collecting images", "Started: counting and checking all synthetic images.", 3, "package")
        rows, bad, sets, targets = scan(ctx, cfg)
        if not rows:
            die(f"No generated images found in {ctx.jobs}. Is this the right folder?")
        total = sum(r["bytes"] for r in rows)
        txt = counts_text(rows, bad, sets, targets)
        log("\n" + txt)

        # ---- 1) small counts ZIP first
        meta = out / "_index"
        meta.mkdir(exist_ok=True)
        write_index(meta / "image_index.csv", rows)
        with open(meta / "image_sets.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sets[0].keys()))
            w.writeheader()
            w.writerows(sets)
        (meta / "counts.txt").write_text(txt, encoding="utf-8")
        (meta / "damaged_skipped.txt").write_text("\n".join(bad) + "\n", encoding="utf-8")
        (meta / "README.txt").write_text(README, encoding="utf-8")
        counts_zip = out / f"IMAGE_COUNTS_{stamp}.zip"
        with zipfile.ZipFile(counts_zip, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(meta.iterdir()):
                z.write(f, f.name)
        log(f"   counts ZIP: {counts_zip} ({human(counts_zip.stat().st_size)})")

        exe, conf = (None, "upload switched off")
        if not a.no_upload:
            exe, conf = rclone_setup(ctx)
        up = cfg["upload"]
        dest = f"{up['remote']}:{up['folder']}/{cfg['run_name']}/synthetic_images_{stamp}"
        if exe:
            ok, err = rclone_copy(exe, conf, out, dest, include=[counts_zip.name], timeout=3600)
            log(f"   counts ZIP {'uploaded to ' + dest if ok else 'upload failed: ' + err}")
        short = txt.split("\n\n")[0]
        nt.send("Image counts ready", f"{short}\nAll images about {human(total)}. Making the image ZIPs now.",
                4, "bar_chart", file=counts_zip)
        if a.counts_only:
            log("--counts-only: done.")
            return

        # ---- 2) image ZIP parts
        free_local = shutil.disk_usage(out).free
        if free_local < total * 1.05 + 2 * 2**30:
            msg = (f"Not enough free disk space on this drive: need about {human(total * 1.05)}, "
                   f"free {human(free_local)}. Free some space or set work_dir to a bigger drive.")
            nt.send("Collect images STOPPED", msg, 5, "x")
            die(msg)
        parts = plan_parts(rows, int(a.part_gb * 2**30))
        n = len(parts)
        log(f"   {len(rows):,} images ({human(total)}) -> {n} ZIP parts of about {a.part_gb:g} GB")
        names = []
        for i, part in enumerate(parts, 1):
            zp = out / f"SYNTHETIC_IMAGES_{stamp}_part{i:02d}of{n:02d}.zip"
            names.append(zp.name)
            if zp.exists() and zip_ok(zp, len(part)):
                log(f"   part {i}/{n} already done")
                continue
            tmp = zp.with_name(zp.name + ".tmp")
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
                z.writestr("README.txt", README)
                z.write(meta / "image_index.csv", "image_index.csv")
                z.write(meta / "counts.txt", "counts.txt")
                for r in part:
                    z.write(r["_src"], r["file"])
            tmp.replace(zp)
            log(f"   part {i}/{n} done: {zp.name} ({human(zp.stat().st_size)})")
            if i == 1 or i == n or i % 3 == 0:
                nt.progress(f"Image ZIP part {i}/{n} done.")

        # ---- 3) upload
        if not exe:
            note = f"Not uploaded ({conf}). The ZIPs are on this PC in {out}"
        else:
            free = rclone_free(exe, conf, up["remote"])
            need = sum((out / x).stat().st_size for x in names)
            if free is not None and free < need * 1.02:
                note = (f"NOT uploaded: Google Drive has only {human(free)} free, the images need "
                        f"{human(need)}. The ZIPs are on this PC in {out} - please copy that folder to a "
                        f"USB/external disk.")
            else:
                nt.send("Uploading images", f"{n} ZIP parts, {human(need)}. This can take many hours.", 3,
                        "arrow_up")
                ok, err = rclone_copy(exe, conf, out, dest, include=["*.zip"])
                note = (f"All {n} parts uploaded to {dest}" if ok else
                        f"Upload not complete ({err.strip()[-200:]}). Run collect_images.py again: it "
                        f"continues where it stopped.")
        log("   " + note)
        nt.send("COLLECT IMAGES FINISHED", f"{len(rows):,} images, {n} ZIP parts, {human(total)}.\n{note}", 4,
                "white_check_mark")
        log("COLLECT IMAGES DONE.")
        print("\n" + "=" * 70 + f"\nDONE. {len(rows):,} images.\n{note}\nFolder: {out}\n" + "=" * 70)
    except SystemExit:
        raise
    except Exception as e:
        import traceback
        warn(traceback.format_exc())
        nt.send("Collect images FAILED", f"{type(e).__name__}: {e}\nRun collect_images.py again.", 5, "x")
        raise
    finally:
        nt.flush(120)


if __name__ == "__main__":
    main()
