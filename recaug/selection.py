"""Generator selection after the screening stage."""
from __future__ import annotations

from pathlib import Path

from .utils import die, log, read_json, warn
from .context import Ctx
from .plan import Plan


def select_generators(ctx: Ctx, plan: Plan, cands: list, smoke: bool) -> list:
    import numpy as np
    cfg = ctx.cfg
    rows = []
    base = [r for r in plan.clf_rows if r["arm"] == "baseline" and r["ds"] == "plantdoc" and r["r"] == 0
            and r["backbone"] == cfg["screen_backbone"] and r["seed"] in cfg["screen_seeds"]]
    base_val = [read_json(Path(plan.jobs[r["job"]]["out"]) / "result.json") for r in base]
    base_val = [b["val"]["target_recall"] for b in base_val if b]
    b0 = float(np.mean(base_val)) if base_val else float("nan")
    for c in cands:
        g = c["name"]
        ok = (ctx.models_dir() / g / "model_info.json").exists() and \
            (read_json(ctx.models_dir() / g / "model_info.json") or {}).get("ok")
        res = [read_json(Path(plan.jobs[r["job"]]["out"]) / "result.json") for r in plan.clf_rows
               if r["gen"] == g and r["arm"] == "B" and r["generation"] == 1]
        res = [x for x in res if x]
        m = read_json(Path(plan.jobs[f"pd/r0/{g}/root/S1_m"]["out"]) / "metrics.json") \
            if f"pd/r0/{g}/root/S1_m" in plan.jobs else None
        row = {"generator": g, "repo": c["repo"], "family": c["family"], "usable": bool(ok and res and m),
               "val_recall_baseline": b0}
        if row["usable"]:
            row["val_recall_with_synth"] = float(np.mean([x["val"]["target_recall"] for x in res]))
            row["recall_gain"] = row["val_recall_with_synth"] - b0
            row.update({k: m[k] for k in ("kid_dino", "kid_inc", "fid_inc", "copy_rate", "diversity")})
        else:
            dl = ctx.jobs / "dl" / g / "log.txt"
            row["problem"] = "failed: see " + str(dl if dl.exists() else ctx.jobs / "pd" / "r0" / g)
        rows.append(row)
    ok_rows = [r for r in rows if r["usable"]]
    if not ok_rows:
        die("No generator candidate worked. See the job logs in work/jobs/dl and work/jobs/pd/r0.")
    def rank(vals, reverse):
        order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=reverse)
        rk = [0] * len(vals)
        for pos, i in enumerate(order):
            rk[i] = pos + 1
        return rk
    rg = rank([r["recall_gain"] for r in ok_rows], True)
    rk = rank([r["kid_dino"] for r in ok_rows], False)
    rc = rank([r["copy_rate"] for r in ok_rows], False)
    for r, a, b, c in zip(ok_rows, rg, rk, rc):
        r["rank_recall_gain"], r["rank_kid"], r["rank_copy"] = a, b, c
        r["score"] = (a + b + c) / 3
    ok_rows.sort(key=lambda r: (r["score"], r["kid_dino"]))
    method = "automatic ranking rule"
    if smoke:
        sel_names = []
        for fam in ("sd", "sdxl"):
            f = [r for r in ok_rows if r["family"] == fam]
            if f:
                sel_names.append(f[0]["generator"])
    elif cfg.get("force_generators"):
        usable = {r["generator"] for r in ok_rows}
        sel_names = [g for g in cfg["force_generators"] if g in usable]
        missing = [g for g in cfg["force_generators"] if g not in usable]
        if missing:
            warn(f"Fixed generator(s) not usable and skipped: {missing}")
        if not sel_names:
            die(f"None of the fixed generators {cfg['force_generators']} worked in the screening.")
        method = "fixed choice after visual check (CONFIG force_generators)"
        log(f"Using the FIXED generator choice: {sel_names} (automatic rule would pick "
            f"{[r['generator'] for r in ok_rows[: cfg['top_k']]]})")
    else:
        sel_names = [r["generator"] for r in ok_rows[: cfg["top_k"]]]
    auto = [r["generator"] for r in ok_rows[: cfg["top_k"]]]
    for r in rows:
        r["selected"] = r["generator"] in sel_names
        r["selection_order"] = sel_names.index(r["generator"]) + 1 if r["generator"] in sel_names else ""
        r["auto_rule_pick"] = r["generator"] in auto
        r["selection_method"] = method
    import pandas as pd
    (ctx.results / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ctx.results / "tables" / "generator_screening.csv", index=False)
    log("Generator screening (validation split):")
    for r in rows:
        if r["usable"]:
            log(f"   {r['generator']:6s} gain {r['recall_gain']:+.3f}  KID(dino) {r['kid_dino']:.4f}  "
                f"copy {r['copy_rate']:.2f}  score {r['score']:.2f}  {'SELECTED' if r['selected'] else ''}")
        else:
            log(f"   {r['generator']:6s} NOT USABLE ({r['problem']})")
    by = {c["name"]: c for c in cands}
    return [by[n] for n in sel_names]
