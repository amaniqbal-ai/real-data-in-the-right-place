"""Main orchestration of the experiment."""
from __future__ import annotations

import shutil
import time
from collections import Counter

from .config import TINY
from .utils import die, log, read_json, warn, write_json
from .context import Ctx
from .data import _read_csv, make_splits
from .plan import Plan, plan_main, plan_screening
from .env import GPUMonitor
from .notify import Notifier
from .upload import Uploader
from .scheduler import Scheduler
from .selection import select_generators
from .analysis import analyse


def _screening_text(ctx: Ctx) -> str:
    try:
        rows = _read_csv(ctx.results / "tables" / "generator_screening.csv")
    except Exception:
        return "(screening table not found)"
    ok = [r for r in rows if r.get("usable") == "True"]
    ok.sort(key=lambda r: float(r.get("score") or 99))
    lines = [f"Baseline recall ({ctx.cfg['budget']} real, validation): {float(ok[0]['val_recall_baseline']):.3f}"
             if ok else ""]
    for k, r in enumerate(ok, 1):
        lines.append(f"{k}. {r['generator']}: recall gain {float(r['recall_gain']):+.3f}, "
                     f"KID {float(r['kid_dino']):.4f}, copies {float(r['copy_rate']):.2f}"
                     f"{'  <- selected' if r.get('selected') == 'True' else ''}")
    bad = [r["generator"] for r in rows if r.get("usable") != "True"]
    if bad:
        lines.append("Not usable (failed to download/load/train): " + ", ".join(bad))
    return "\n".join(lines)


def run_flow(ctx: Ctx, devices: list, label: str, smoke: bool, notifier=None) -> str:
    cfg = ctx.cfg
    infos = {"plantdoc": read_json(ctx.data / "plantdoc" / "READY.json")}
    if cfg["dataset2"]["enabled"]:
        infos["plantvillage"] = read_json(ctx.data / "plantvillage" / "READY.json")
    for ds, info in infos.items():
        make_splits(ctx, ds, info)
    monitor = GPUMonitor(ctx) if not TINY else None
    if monitor:
        monitor.start()
    uploader = Uploader(ctx, suffix="_smoke_test" if smoke else "", notifier=notifier)
    sch = Scheduler(ctx, devices, monitor, uploader, notifier)
    nt = notifier or Notifier({"notify": {}})
    try:
        cands = cfg["generator_candidates"]
        # GPU self-test on every device
        plan = Plan(ctx)
        plan.ds_info = infos
        if smoke or not ctx.done("gputest"):
            gp = Plan(ctx)
            for d in devices:
                gp.add(f"gputest/dev{d}_{int(time.time())}", "gputest", [], {}, prio=(0, 0, 0))
            # pin each test to its own device by giving it a full GPU
            for jid, d in zip(gp.jobs, devices):
                gp.jobs[jid]["slots"] = cfg["slots_per_gpu"]
            _, fl = sch.run(gp.jobs, f"{label} GPU self-test")
            if fl:
                die(f"GPU self-test failed on: {list(fl)}. See work/jobs/gputest/*/log.txt")
            ctx.mark("gputest")
        # screening
        plan_screening(plan, cands)
        done, failed = sch.run(plan.jobs, f"{label} generator screening")
        selected = select_generators(ctx, plan, cands, smoke)
        write_json(ctx.results / "selected_generators.json", selected)
        log(f"Selected generators: {[s['name'] for s in selected]}")
        if not smoke and cfg.get("stop_after_screening") and not ctx.done("main_approved"):
            _copy_data_reports(ctx, infos)
            uploader.push(wait=True)
            msg = (_screening_text(ctx) + "\n\nSTAGE 1 COMPLETE. The computer is now free. "
                   "To start stage 2 (main experiment), run: python run.py --continue")
            log(msg.replace("\n", " | "))
            nt.send("STAGE 1 COMPLETE - 7-model screening results", msg, 4, "white_check_mark",
                    file=ctx.results / "tables" / "generator_screening.csv")
            return "stage1"
        nt.send(f"{label}: screening done", _screening_text(ctx), 3, "bar_chart")
        uploader.push()
        # main experiment
        plan_main(plan, selected)
        write_json(ctx.results / "plan_summary.json",
                   {"jobs": len(plan.jobs), "by_kind": Counter(j["kind"] for j in plan.jobs.values()),
                    "classifier_conditions": len(plan.clf_rows)})
        done, failed = sch.run(plan.jobs, f"{label} main experiment")
        if failed:
            warn(f"{len(failed)} jobs failed (listed in results/logs). The analysis uses everything that finished. "
                 f"Run the same command again to retry them.")
        nt.send(f"{label}: main experiment finished", f"{len(done)} jobs done, {len(failed)} failed. "
                f"Running the analysis now.", 3, "gear")
        analyse(ctx, plan, selected)
        _copy_data_reports(ctx, infos)
        uploader.push(wait=True)
        if smoke and failed:
            bad_real = [f for f, why in failed.items() if why != "dependency failed"
                        and not f.startswith("dl/") and "/root/" not in f]
            if bad_real:
                die(f"SMOKE TEST: {len(bad_real)} jobs failed, e.g. {bad_real[:3]}. "
                    f"Fix before the full run (logs in work/smoke/jobs/...).")
    finally:
        if monitor:
            monitor.stop_flag = True
    return "done"


def _copy_data_reports(ctx: Ctx, infos: dict) -> None:
    for ds in infos:
        src = ctx.data / ds / "inspection"
        dst = ctx.results / "data_report" / ds
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            for f in src.iterdir():
                if f.is_file():
                    shutil.copy2(f, dst / f.name)
        write_json(dst / "dataset_summary.json", infos[ds])
