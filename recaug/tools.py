"""Side tools: stop stage 2 and export of the results."""
from __future__ import annotations

import copy
import os
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from .config import PIPELINE_VERSION, ROOT
from .utils import atomic_write_text, human, log, read_json, warn, write_json
from .context import Ctx
from .data import _write_csv
from .upload import rclone_setup
from .scheduler import _kill_tree, _pid_alive
from .samples import make_samples_pdf


def stop_stage2(ctx: Ctx, notifier) -> None:
    """Stop the running pipeline (and all its workers) and cancel the stage-2 approval."""
    killed = []
    lock = ctx.work / "MAIN.pid"
    try:
        import psutil
        if lock.exists():
            pid = int(lock.read_text().strip())
            if psutil.pid_exists(pid) and "run.py" in " ".join(psutil.Process(pid).cmdline()):
                _kill_tree(pid)
                killed.append(pid)
        for pf in ctx.jobs.rglob("RUNNING.pid"):
            try:
                wp = int(pf.read_text().strip())
                if _pid_alive(wp, "--worker"):
                    _kill_tree(wp)
                    killed.append(wp)
            except Exception:
                pass
    except Exception as e:
        warn(f"could not stop all processes: {e}")
    appr = ctx.state / "main_approved.ok"
    if appr.exists():
        appr.unlink()
    msg = (f"Stopped {len(killed)} process(es) and cancelled stage 2. Finished work is kept. "
           f"run.py now stops after the screening again; run.py --continue resumes stage 2.")
    log(msg)
    notifier.send("Stage 2 STOPPED", msg, 4, "stop_sign")


# ============================================================================ #
# EXPORT (run.py --export): two ZIP files -> paper results (small) + full release
# ============================================================================ #
_CHAIN_TEXT = {"root": "generation 1 (shared start: generator trained on real seeds)",
               "gs": "arm A/C chain: generator retrained on synthetic images only",
               "acc": "ACC chain: generator retrained on real + all earlier synthetic images",
               "nr": "no-recursion control: new samples from the generation-0 generator"}


def _chain_text(ch: str) -> str:
    if ch.startswith("ga"):
        return f"real-anchored chain: generator retrained on {ch[2:]} real + synthetic images (arm B/D or sweep)"
    return _CHAIN_TEXT.get(ch, ch)


def _zip_add_tree(z, src: Path, arc: str, skip=()):
    n = 0
    if not src.exists():
        return 0
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src).as_posix()
        if any(s in rel for s in skip) or ".tmp" in p.name:
            continue
        store = p.suffix.lower() in (".png", ".jpg", ".jpeg", ".zip", ".safetensors", ".pdf")
        z.write(p, f"{arc}/{rel}", compress_type=zipfile.ZIP_STORED if store else zipfile.ZIP_DEFLATED)
        n += 1
    return n


def _effective_config(cfg: dict) -> dict:
    c = copy.deepcopy(cfg)
    c.pop("work_dir", None)
    return c


def export_main(ctx: Ctx, notifier) -> None:
    cfg = ctx.cfg
    log("=== EXPORT: paper results + full release ===")
    stamp = time.strftime("%Y-%m-%d")
    out = ctx.work / "export"
    out.mkdir(parents=True, exist_ok=True)
    secrets = ("rclone.conf", "notify.txt", ".env", "token")

    # fresh sample PDF (adds the Original -> Gen 1..5 pages after stage 2)
    try:
        make_samples_pdf(ctx)
    except SystemExit:
        warn("sample PDF skipped (no generated images yet)")
    except Exception as e:
        warn(f"sample PDF skipped: {e}")

    # exact package versions + config + environment
    meta = out / "_meta"
    meta.mkdir(exist_ok=True)
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=300)
        atomic_write_text(meta / "versions.txt", r.stdout)
    except Exception as e:
        atomic_write_text(meta / "versions.txt", f"pip freeze failed: {e}\n")
    write_json(meta / "config_used.json", _effective_config(cfg))
    atomic_write_text(meta / "python_and_os.txt", f"{platform.platform()}\nPython {sys.version}\n"
                                                   f"pipeline v{PIPELINE_VERSION}\n")

    # index of all generated image sets and LoRA weights (what each folder means)
    sets, loras = [], []
    for img_dir in sorted(ctx.jobs.glob("*/r*/*/*/S*/img")):
        ds, r, gen, ch, s = img_dir.relative_to(ctx.jobs).parts[:5]
        n_img = sum(1 for _ in img_dir.glob("*.png"))
        sets.append({"folder": f"generated_images/{ds}/{r}/{gen}/{ch}/{s}", "dataset": ds, "replicate": r,
                     "generator": gen, "chain": ch, "generation": s[1:], "n_images": n_img,
                     "meaning": _chain_text(ch)})
    for ldir in sorted(ctx.jobs.glob("*/r*/*/*/L*/lora")):
        ds, r, gen, ch, L = ldir.relative_to(ctx.jobs).parts[:5]
        loras.append({"folder": f"lora_weights/{ds}/{r}/{gen}/{ch}/{L}", "dataset": ds, "replicate": r,
                      "generator": gen, "chain": ch, "trained_for_generation": int(L[1:]) + 1,
                      "meaning": _chain_text(ch) if ch != "root" else "generation-0 LoRA (real seeds only)"})
    if sets:
        _write_csv(meta / "generated_images_index.csv", sets, list(sets[0].keys()))
    if loras:
        _write_csv(meta / "lora_weights_index.csv", loras, list(loras[0].keys()))

    # ---------------------------------------------------------------- 1) PAPER
    paper = out / f"PAPER_RESULTS_{stamp}.zip"
    tmp = paper.with_name(paper.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        n = _zip_add_tree(z, ctx.results, "results", skip=secrets)
        for ds in ("plantdoc", "plantvillage"):
            d = ctx.data / ds
            n += _zip_add_tree(z, d / "splits", f"data/{ds}/splits")
            n += _zip_add_tree(z, d / "inspection", f"data/{ds}/inspection")
            for f in ("images_final.csv", "READY.json"):
                if (d / f).exists():
                    z.write(d / f, f"data/{ds}/{f}")
                    n += 1
        n += _zip_add_tree(z, meta, "meta")
    os.replace(tmp, paper)
    log(f"   paper ZIP: {paper} ({n} files, {human(paper.stat().st_size)})")

    # ---------------------------------------------------------------- 2) FULL RELEASE
    full = out / f"FULL_RELEASE_{stamp}.zip"
    tmp = full.with_name(full.name + ".part")
    repo = "github_repo"
    big = "zenodo_large_files"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        # code (never secrets)
        code_files = [p for p in sorted(ROOT.glob("*")) if p.is_file() and p.suffix in (".py", ".bat", ".txt", ".md")]
        code_files += sorted((ROOT / "recaug").glob("*.py"))
        for f in code_files:
            if f.name not in secrets:
                z.write(f, f"{repo}/code/{f.relative_to(ROOT).as_posix()}")
        z.write(meta / "versions.txt", f"{repo}/code/versions_exact.txt")
        z.write(meta / "config_used.json", f"{repo}/code/config_used.json")
        for ds in ("plantdoc", "plantvillage"):
            d = ctx.data / ds
            _zip_add_tree(z, d / "splits", f"{repo}/data_splits/{ds}/splits")
            _zip_add_tree(z, d / "inspection", f"{repo}/data_splits/{ds}/inspection")
            if (d / "images_final.csv").exists():
                z.write(d / "images_final.csv", f"{repo}/data_splits/{ds}/images_final.csv")
        _zip_add_tree(z, ctx.results, f"{repo}/results",
                      skip=secrets + ("expert_packet_KEY",))
        for f in ("generated_images_index.csv", "lora_weights_index.csv"):
            if (meta / f).exists():
                z.write(meta / f, f"{repo}/{f}")
        z.writestr(f"{repo}/README.md", _release_readme(ctx, sets, loras))
        z.writestr(f"{repo}/.gitignore", "work/\n.venv/\nrclone.conf\nnotify.txt\n*.zip\n__pycache__/\n")
        # large files for Zenodo / Hugging Face
        for s in sets:
            src = ctx.jobs / s["dataset"] / s["replicate"] / s["generator"] / s["chain"] / f"S{s['generation']}" / "img"
            _zip_add_tree(z, src, f"{big}/{s['folder']}")
        for l in loras:
            src = ctx.jobs / l["dataset"] / l["replicate"] / l["generator"] / l["chain"] / \
                l["folder"].split("/")[-1] / "lora"
            _zip_add_tree(z, src, f"{big}/{l['folder']}")
        for f in ("generated_images_index.csv", "lora_weights_index.csv"):
            if (meta / f).exists():
                z.write(meta / f, f"{big}/{f}")
        z.writestr(f"{big}/README.txt",
                   "Large files for Zenodo or Hugging Face (too big for GitHub).\n"
                   "generated_images/<dataset>/<replicate>/<generator>/<chain>/S<generation>/c<disease>_<index>.png\n"
                   "lora_weights/<dataset>/<replicate>/<generator>/<chain>/L<n>/ (LoRA used to make generation n+1)\n"
                   "See the two *_index.csv files for the meaning of every folder.\n"
                   "Disease index c0..c4 = the 5 target classes listed in github_repo/README.md.\n")
    os.replace(tmp, full)
    log(f"   full release ZIP: {full} ({human(full.stat().st_size)})")

    # ---------------------------------------------------------------- upload + notify
    up_note = "Drive upload skipped"
    try:
        exe, conf = rclone_setup(ctx)
        if exe:
            upc = cfg["upload"]
            base = f"{upc['remote']}:{upc['folder']}/{cfg['run_name']}/export"
            r = subprocess.run([exe, "--config", conf, "copyto", str(paper), f"{base}/{paper.name}", "--retries", "5"],
                               capture_output=True, text=True, timeout=6 * 3600)
            up_note = f"paper ZIP uploaded to {base}" if r.returncode == 0 else f"upload failed: {r.stderr[-200:]}"
            log(f"   {up_note}")
            limit = cfg.get("export_upload_full_max_gb", 5) * 2**30
            if full.stat().st_size <= limit:
                r = subprocess.run([exe, "--config", conf, "copyto", str(full), f"{base}/{full.name}",
                                    "--retries", "5"], capture_output=True, text=True, timeout=12 * 3600)
                log(f"   full release {'uploaded' if r.returncode == 0 else 'upload failed'}")
            else:
                log(f"   full release is {human(full.stat().st_size)}: not uploaded (copy it with an external "
                    f"disk or upload it to Zenodo/Hugging Face directly)")
        else:
            up_note = f"Drive upload skipped: {conf}"
    except Exception as e:
        up_note = f"Drive upload skipped: {e}"
    msg = (f"1) {paper.name}: {human(paper.stat().st_size)} ({up_note}).\n"
           f"2) {full.name}: {human(full.stat().st_size)} - on the PC in work\\export.\n"
           f"File 1 is small enough to share by e-mail.")
    small = paper.stat().st_size < 14_000_000
    notifier.send("EXPORT READY", msg, 4, "package", file=paper if small else None)
    log("EXPORT DONE.\n" + msg)


def _release_readme(ctx: Ctx, sets: list, loras: list) -> str:
    cfg = ctx.cfg
    info = read_json(ctx.data / "plantdoc" / "READY.json", {})
    sel = [g["name"] for g in (read_json(ctx.results / "selected_generators.json", []) or [])]
    targets = info.get("targets") or cfg["plantdoc_targets"]
    report = ""
    if (ctx.results / "REPORT.md").exists():
        report = (ctx.results / "REPORT.md").read_text(encoding="utf-8", errors="replace")
    lines = [
        "# The Self-Consuming Field: recursive synthetic augmentation of rare plant-disease classes", "",
        "Code, data splits and results for the study of what happens when diffusion models are retrained on "
        "their own synthetic images, and how many real images are needed to keep rare-disease recall.", "",
        "## Contents", "",
        "| Folder | What |", "|---|---|",
        "| `code/` | Complete pipeline (`run.py`, package `recaug/`), Windows launchers, pinned requirements, "
        "exact package versions, the configuration used |",
        "| `data_splits/` | Train/validation/test splits (3 replicates), the final image list after de-duplication, "
        "dataset inspection reports |",
        "| `results/` | Tables (CSV), figures (PNG/PDF), REPORT.md, sample-image PDF, logs |",
        "| `generated_images_index.csv`, `lora_weights_index.csv` | Meaning of every folder of the large files |",
        "", "Generated images and LoRA weights are too large for GitHub; they are published separately "
        "(Zenodo / Hugging Face): add the link here.", "",
        "## Setup used", "",
        f"- Datasets: PlantDoc ({info.get('n_final', '?')} images after cleaning, {len(info.get('classes', []))} classes) "
        f"and PlantVillage (second dataset). Datasets are NOT redistributed; download them from their original sources.",
        f"- Rare target classes ({cfg['budget']} real training images each): " + ", ".join(targets) + ".",
        f"- Generators (LoRA fine-tuned): {', '.join(sel) if sel else 'see results/selected_generators.json'}; "
        f"{cfg['generations']} recursive generations, {cfg['replicates']} replicates.",
        f"- Classifiers: {', '.join(cfg['classifier']['backbones'])}; seeds {cfg['classifier']['seeds']}.",
        f"- Image sets: {len(sets)}; LoRA weights: {len(loras)}.", "",
        "## How to reproduce", "",
        "Install the requirements, then run `python run.py` (stage 1: smoke test + generator screening) and "
        "`python run.py --continue` (stage 2: main experiment). On Windows, RUN.bat and CONTINUE.bat do the same. "
        "Exact package versions: `code/versions_exact.txt`.", "",
        "## Citation", "", "Add the paper reference here.", "",
        "---", "", "## Results report (copied from results/REPORT.md)", "", report]
    return "\n".join(lines)
