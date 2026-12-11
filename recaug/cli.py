"""Command-line entry point."""
from __future__ import annotations

import argparse
import copy
import os
import sys
import traceback
from pathlib import Path

from .config import CONFIG, PIPELINE_VERSION, ROOT, SCRIPT, SMOKE_OVERRIDE, TINY, TINY_OVERRIDE, deep_update
from .utils import _LAST_ERROR, atomic_write_text, die, log, read_json, set_log_file, warn
from .context import Ctx
from .data import prepare_dataset
from .worker import worker_main
from .env import env_check
from .notify import Notifier
from .scheduler import _pid_alive, _worker_env
from .pipeline import run_flow
from .samples import show_samples_main
from .tools import export_main, stop_stage2


def load_config() -> dict:
    cfg = copy.deepcopy(CONFIG)
    ov = ROOT / "config_override.json"
    if ov.exists():
        cfg = deep_update(cfg, read_json(ov, {}))
        log(f"Loaded overrides from {ov.name}")
    if TINY:
        cfg = deep_update(cfg, TINY_OVERRIDE)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="PlantDoc self-consuming augmentation pipeline")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--skip-smoke", action="store_true", help="skip the smoke test (not recommended)")
    ap.add_argument("--smoke-only", action="store_true", help="run only the smoke test")
    ap.add_argument("--redo-smoke", action="store_true", help="run the smoke test again")
    ap.add_argument("--samples", action="store_true", help="make the sample PDF of the screened models and send it")
    ap.add_argument("--stop-stage2", action="store_true", help="stop the running pipeline and cancel stage 2")
    ap.add_argument("--export", action="store_true", help="make the paper ZIP and the full release ZIP")
    ap.add_argument("--continue", dest="cont", action="store_true",
                    help="approve stage 2: run the main experiment after the screening")
    args = ap.parse_args()
    if args.worker:
        sys.exit(worker_main(args.worker))

    cfg = load_config()
    work = Path(cfg["work_dir"]) if cfg["work_dir"] else ROOT / "work"
    work.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(cfg, work, "main")
    (ctx.results / "logs").mkdir(parents=True, exist_ok=True)
    set_log_file(ctx.results / "logs" / "pipeline_log.txt")
    if args.samples or args.stop_stage2 or args.export:   # side tools: never take or remove the main lock
        set_log_file(ctx.results / "logs" / "tools_log.txt")
        nt = Notifier(cfg)
        try:
            if args.samples:
                show_samples_main(ctx, nt)
            elif args.export:
                export_main(ctx, nt)
            else:
                stop_stage2(ctx, nt)
        finally:
            nt.flush(120)
        return
    lock = work / "MAIN.pid"
    if lock.exists():
        try:
            if _pid_alive(int(lock.read_text().strip()), SCRIPT.name):
                die("Another copy of the pipeline is already running (work/MAIN.pid). Close it first.")
        except ValueError:
            pass
    atomic_write_text(lock, str(os.getpid()))
    os.environ.update(_worker_env(ctx))
    log(f"PlantDoc pipeline v{PIPELINE_VERSION} starting. Work folder: {work}")
    notifier = Notifier(cfg)
    if args.cont:
        ctx.mark("main_approved")
        log("Stage 2 approved (--continue): the main experiment will run after the screening.")
    try:
        env = env_check(ctx)
        devices = env["devices"]
        if env.get("min_vram_gb") and env["min_vram_gb"] < 40:
            cfg["job_slots"].update({"lora_sd": 2, "lora_sdxl": 2, "sample_sdxl": 2})
            log(f"   GPU has {env['min_vram_gb']} GB: LoRA training gets the whole GPU")
        stage = "stage 2 (main experiment)" if ctx.done("main_approved") else "stage 1 (smoke test + screening)"
        gpus = ", ".join(g["name"] for g in env.get("gpus", [])) or "CPU test mode"
        notifier.send("Pipeline started", f"Running {stage}.\nGPU: {gpus}\nFree disk: {env['disk_free_gb']} GB", 3,
                      "rocket")
        # ---- data (shared by smoke test and main run)
        log("=== Phase 1: data ===")
        prepare_dataset(ctx, "plantdoc")
        if cfg["dataset2"]["enabled"]:
            prepare_dataset(ctx, "plantvillage")
        if not ctx.done("data_notified"):
            pdi = read_json(ctx.data / "plantdoc" / "READY.json", {})
            notifier.send("Data ready", f"PlantDoc: {pdi.get('n_final')} images, {len(pdi.get('classes', []))} "
                          f"classes, {pdi.get('n_bad', 0)} unreadable, {pdi.get('n_exact_dups', 0)} exact duplicates, "
                          f"{pdi.get('n_label_conflicts', 0)} label conflicts removed.", 2, "seedling")
            ctx.mark("data_notified")
        # ---- smoke test
        sctx = Ctx(deep_update(cfg, SMOKE_OVERRIDE), work / "smoke", "smoke")
        if args.redo_smoke:
            for f in sctx.state.glob("*.ok"):
                f.unlink()
        if not args.skip_smoke and not sctx.done("smoke_passed"):
            log("=== Phase 3: SMOKE TEST (whole pipeline in miniature) ===")
            notifier.send("Smoke test started", "Every step is tested in miniature first (about 1-2 hours, "
                          "mostly model downloads).", 2, "test_tube")
            run_flow(sctx, devices, "SMOKE", smoke=True, notifier=notifier)
            sctx.mark("smoke_passed")
            log("SMOKE TEST PASSED. Starting the full run.")
            notifier.send("Smoke test PASSED", "All steps work. Starting the real run now.", 4, "white_check_mark")
        if args.smoke_only:
            log("--smoke-only given: stopping here.")
            return
        # ---- full run
        log("=== Phases 4-7: full experiment ===")
        res = run_flow(ctx, devices, "FULL", smoke=False, notifier=notifier)
        if res == "stage1":
            log("STAGE 1 COMPLETE. Results sent. To run the main experiment: run `python run.py --continue`")
            sys.exit(10)
        ctx.mark("full_complete")
        log("ALL DONE. Results: " + str(ctx.results))
        notifier.send("ALL DONE", "The full experiment is finished. REPORT.md is attached; all files are in "
                      "Google Drive (if configured) and in work/results.", 5, "tada",
                      file=ctx.results / "REPORT.md")
    except KeyboardInterrupt:
        warn("Stopped by user. Run the same command again to continue where it stopped.")
        notifier.send("Stopped", "Stopped by the user (Ctrl+C or window closed). Run `python run.py` to "
                      "continue.", 4, "pause_button")
        sys.exit(130)
    except SystemExit as e:
        if e.code not in (0, None, 10):
            notifier.send("STOPPED WITH ERROR", (_LAST_ERROR[0] or f"exit code {e.code}")[:3000] +
                          "\nFix the problem, then run `python run.py` again.", 5, "rotating_light",
                          file=ctx.results / "logs" / "pipeline_log.txt")
        raise
    except Exception:
        tb = traceback.format_exc()
        log(tb, "ERROR")
        notifier.send("CRASHED", tb[-3000:] + "\nRun `python run.py` again; it continues where it stopped.",
                      5, "rotating_light", file=ctx.results / "logs" / "pipeline_log.txt")
        raise
    finally:
        notifier.flush()
        try:
            lock.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()
