"""Analysis: tables, bootstrap confidence intervals, mixed models and figures."""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

from .config import PIPELINE_VERSION
from .utils import atomic_write_text, log, read_json, warn
from .context import Ctx
from .plan import Plan
from .expert import expert_packet


def _load_results(ctx: Ctx, plan: Plan):
    import pandas as pd
    recs, cls_recs, preds = [], [], {}
    cache = {}
    for row in plan.clf_rows:
        jid = row["job"]
        if jid not in cache:
            cache[jid] = read_json(Path(plan.jobs[jid]["out"]) / "result.json")
        res = cache[jid]
        if not res:
            continue
        rec = dict(row)
        for sp in ("test", "val"):
            rec[f"{sp}_target_recall"] = res[sp]["target_recall"]
            rec[f"{sp}_macro_f1"] = res[sp]["macro_f1"]
            rec[f"{sp}_accuracy"] = res[sp]["accuracy"]
        rec["n_train_syn"] = res["n_train_syn"]
        recs.append(rec)
        info = plan.ds_info[row["ds"]]
        for t in info["targets"]:
            ci = info["classes"].index(t)
            cls_recs.append({**{k: row[k] for k in ("ds", "r", "gen", "arm", "generation", "backbone", "seed")},
                             "cls": t, "recall": res["test"]["per_class_recall"][ci]})
        preds[jid] = (res["test"]["y"], res["test"]["pred"])
    syn = []
    for row in plan.syn_rows:
        m = read_json(Path(plan.jobs[row["metrics"]]["out"]) / "metrics.json")
        if m:
            syn.append({**row, **{k: v for k, v in m.items() if k != "per_class"}})
    return pd.DataFrame(recs), pd.DataFrame(cls_recs), pd.DataFrame(syn), preds


def _boot_ci(ctx, plan, runs, preds, ds, iters, other=None):
    """Bootstrap CI over test images (stratified by class). runs/other: lists of job ids
    matched by replicate (paired difference when other is given)."""
    import numpy as np
    info = plan.ds_info[ds]
    tid = [info["classes"].index(t) for t in info["targets"]]
    rng = np.random.default_rng(0)
    data = []
    for k, jid in enumerate(runs):
        y, p = map(np.asarray, preds[jid])
        q = np.asarray(preds[other[k]][1]) if other else None
        strata = [np.where(y == c)[0] for c in tid]
        data.append((y, p, q, strata))
    vals = []
    for _ in range(iters):
        acc = []
        for y, p, q, strata in data:
            rs = []
            for c, ix in zip(tid, strata):
                if len(ix) == 0:
                    continue
                b = ix[rng.integers(0, len(ix), len(ix))]
                v = (p[b] == c).mean()
                if q is not None:
                    v -= (q[b] == c).mean()
                rs.append(v)
            acc.append(np.mean(rs))
        vals.append(np.mean(acc))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def analyse(ctx: Ctx, plan: Plan, selected: list) -> dict:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = ctx.cfg
    log("=== Phase 6: analysis ===")
    T = ctx.results / "tables"
    F = ctx.results / "figures"
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    df, dfc, syn, preds = _load_results(ctx, plan)
    if df.empty:
        warn("No classifier results to analyse.")
        return {}
    df.to_csv(T / "classifier_runs.csv", index=False)
    dfc.to_csv(T / "per_class_recall.csv", index=False)
    syn.to_csv(T / "generator_metrics.csv", index=False)
    G = cfg["generations"]
    B = cfg["budget"]
    iters = cfg["bootstrap_iters"]
    main_gen = selected[0]["name"]

    # ---- summary with bootstrap CIs, and paired difference vs arm B
    jobs_of = defaultdict(list)
    for row in plan.clf_rows:
        if (Path(plan.jobs[row["job"]]["out"]) / "result.json").exists():
            jobs_of[(row["ds"], row["gen"], row["arm"], row["generation"], row["backbone"])].append(
                (row["r"], row["seed"], row["job"]))
    summ = []
    for key, lst in sorted(jobs_of.items(), key=lambda kv: str(kv[0])):
        ds, gen, arm, n, bb = key
        sub = df[(df.ds == ds) & (df.gen == gen) & (df.arm == arm) & (df.generation == n) & (df.backbone == bb)]
        lo, hi = _boot_ci(ctx, plan, [j for *_x, j in lst], preds, ds, iters)
        row = {"dataset": ds, "generator": gen, "arm": arm, "generation": n, "backbone": bb,
               "n_runs": len(sub), "target_recall_mean": sub.test_target_recall.mean(),
               "target_recall_sd": sub.test_target_recall.std(ddof=1) if len(sub) > 1 else float("nan"),
               "ci95_low": lo, "ci95_high": hi, "macro_f1_mean": sub.test_macro_f1.mean(),
               "accuracy_mean": sub.test_accuracy.mean()}
        if arm not in ("B", "baseline", "realfull") and arm != "-":
            ref = {(r, s): j for r, s, j in jobs_of.get((ds, gen, "B", n, bb), [])}
            pairs = [(j, ref[(r, s)]) for r, s, j in lst if (r, s) in ref]
            if pairs:
                d = [df.loc[df.job == a, "test_target_recall"].iloc[0] - df.loc[df.job == b, "test_target_recall"].iloc[0]
                     for a, b in pairs]
                dlo, dhi = _boot_ci(ctx, plan, [a for a, _ in pairs], preds, ds, iters, [b for _, b in pairs])
                row.update(diff_vs_B=float(np.mean(d)), diff_ci95_low=dlo, diff_ci95_high=dhi)
        if arm != "baseline":
            refb = {(r, s): j for r, s, j in jobs_of.get((ds, "-", "baseline", 0, bb), [])}
            pairs = [(j, refb[(r, s)]) for r, s, j in lst if (r, s) in refb]
            if pairs:
                d = [df.loc[df.job == a, "test_target_recall"].iloc[0] - df.loc[df.job == b, "test_target_recall"].iloc[0]
                     for a, b in pairs]
                dlo, dhi = _boot_ci(ctx, plan, [a for a, _ in pairs], preds, ds, iters, [b for _, b in pairs])
                row.update(diff_vs_baseline=float(np.mean(d)), diff_base_ci95_low=dlo, diff_base_ci95_high=dhi)
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(T / "summary_by_condition.csv", index=False)

    # baseline lookups (shared across generators)
    def base_of(ds, bb, arm="baseline"):
        s = summ[(summ.dataset == ds) & (summ.arm == arm) & (summ.backbone == bb)]
        return float(s.target_recall_mean.iloc[0]) if len(s) else float("nan")

    # ---- area under recall-vs-generation and time-to-failure (per run)
    runs = []
    for (ds, gen, arm, bb, r, sd), sub in df[df.generation > 0].groupby(["ds", "gen", "arm", "backbone", "r", "seed"]):
        sub = sub.sort_values("generation")
        bl = df[(df.ds == ds) & (df.arm == "baseline") & (df.backbone == bb) & (df.r == r) & (df.seed == sd)]
        b0 = float(bl.test_target_recall.iloc[0]) if len(bl) else float("nan")
        rec = sub.test_target_recall.values
        fail = [int(g) for g, v in zip(sub.generation, rec) if v < 0.5 * b0]
        r1 = float(rec[0])
        half = [int(g) for g, v in zip(sub.generation, rec) if g > 1 and r1 > 0 and v < 0.5 * r1]
        runs.append({"dataset": ds, "generator": gen, "arm": arm, "backbone": bb, "r": r, "seed": sd,
                     "auc_mean_recall": float(np.mean(rec)), "gen1_recall": r1, "final_recall": float(rec[-1]),
                     "recursion_decline": r1 - float(rec[-1]),
                     "relative_decline": (r1 - float(rec[-1])) / r1 if r1 > 0 else None,
                     "half_life_generation": half[0] if half else None,
                     "baseline_recall": b0, "below_half_baseline_from_gen": fail[0] if fail else None})
    runs = pd.DataFrame(runs)
    runs.to_csv(T / "auc_and_time_to_failure_per_run.csv", index=False)
    if len(runs):
        agg = runs.groupby(["dataset", "generator", "arm", "backbone"]).agg(
            auc_mean=("auc_mean_recall", "mean"), auc_sd=("auc_mean_recall", "std"),
            gen1_recall=("gen1_recall", "mean"), final_recall=("final_recall", "mean"),
            recursion_decline=("recursion_decline", "mean"),
            recursion_decline_sd=("recursion_decline", "std"),
            relative_decline=("relative_decline", "mean"),
            runs_halved_vs_gen1=("half_life_generation", lambda s: int(s.notna().sum())),
            median_half_life_generation=("half_life_generation", lambda s: float(np.nanmedian(s.astype(float)))
                                         if s.notna().any() else None),
            n_runs=("auc_mean_recall", "size")).reset_index()
        agg.to_csv(T / "auc_and_time_to_failure.csv", index=False)

    # ---- anchor sweep
    sweep = []
    for b in [0] + list(cfg["anchor_sweep"]) + [B]:
        arm = "A" if b == 0 else ("B" if b == B else f"SW{b}")
        ch = "gs" if b == 0 else f"ga{b}"
        for bb in cfg["sweep_backbones"]:
            s = summ[(summ.dataset == "plantdoc") & (summ.generator == main_gen) & (summ.arm == arm)
                     & (summ.backbone == bb) & (summ.generation == G)]
            a = runs[(runs.dataset == "plantdoc") & (runs.generator == main_gen) & (runs.arm == arm)
                     & (runs.backbone == bb)] if len(runs) else runs
            m = syn[(syn.ds == "plantdoc") & (syn.gen == main_gen) & (syn.chain == ch) & (syn.generation == G)] \
                if len(syn) else syn
            ro = summ[(summ.dataset == "plantdoc") & (summ.arm == (f"RO{b}" if 0 < b < B else
                     ("baseline" if b == B else "none"))) & (summ.backbone == bb)]
            sweep.append({"anchor_b": b, "arm": arm, "backbone": bb,
                          "real_only_recall": float(ro.target_recall_mean.iloc[0]) if len(ro) else None,
                          "real_only_ci_low": float(ro.ci95_low.iloc[0]) if len(ro) else None,
                          "real_only_ci_high": float(ro.ci95_high.iloc[0]) if len(ro) else None,
                          "final_recall": float(s.target_recall_mean.iloc[0]) if len(s) else None,
                          "final_ci_low": float(s.ci95_low.iloc[0]) if len(s) else None,
                          "final_ci_high": float(s.ci95_high.iloc[0]) if len(s) else None,
                          "auc_mean_recall": float(a.auc_mean_recall.mean()) if len(a) else None,
                          "kid_dino_final": float(m.kid_dino.mean()) if len(m) else None,
                          "diversity_final": float(m.diversity.mean()) if len(m) else None,
                          "copy_rate_final": float(m.copy_rate.mean()) if len(m) else None})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(T / "anchor_sweep.csv", index=False)

    # ---- mixed-effects model
    mm_txt = []
    try:
        import statsmodels.formula.api as smf
        for ds in sorted(dfc.ds.unique()):
            d = dfc[(dfc.ds == ds) & (dfc.gen == main_gen) & (dfc.generation > 1)
                    & (dfc.arm.isin(["A", "B", "C", "D", "NR", "ACC"]))].dropna(subset=["recall"]).copy()
            if d.arm.nunique() < 2 or d.r.nunique() < 2:
                mm_txt.append(f"[{ds}] not enough data for a mixed model")
                continue
            d["generation"] = d.generation.astype(int)
            d["replicate"] = d.r.astype(str)
            formula = "recall ~ C(arm, Treatment('B')) * C(generation)"
            try:
                md = smf.mixedlm(formula, d, groups=d["replicate"],
                                 vc_formula={"cls": "0 + C(cls)", "backbone": "0 + C(backbone)"})
                fit = md.fit(method=["lbfgs", "powell"], reml=True)
                mm_txt.append(f"===== {ds}: linear mixed model, generations 2-{G} (generation 1 is the shared "
                              f"starting point of the arms and is excluded to avoid counting the same runs "
                              f"several times); random intercept: replicate; variance components: target "
                              f"class, backbone =====\n{fit.summary()}")
            except Exception as e:
                ols = smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": d["replicate"].astype("category").cat.codes})
                mm_txt.append(f"===== {ds}: mixed model did not converge ({e}); OLS with replicate-"
                              f"clustered standard errors instead =====\n{ols.summary()}")
    except Exception as e:
        mm_txt.append(f"statistical model failed: {e}")
    atomic_write_text(T / "mixed_model.txt", "\n\n".join(mm_txt))

    # ---- figures
    colors = {"A": "#c0392b", "B": "#159a86", "C": "#2f6fde", "D": "#e08a1e", "NR": "#7a4fd6",
              "ACC": "#6b7c2a", "SW5": "#f1948a", "SW10": "#e59866", "SW20": "#a3e4d7"}

    def save(fig, name):
        if not fig.legends:
            fig.tight_layout()
        fig.savefig(F / f"{name}.png", dpi=200, bbox_inches="tight")
        fig.savefig(F / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    for ds in sorted(summ.dataset.unique()):
        for gen in [s["name"] for s in selected]:
            s0 = summ[(summ.dataset == ds) & (summ.generator == gen)]
            if s0.empty:
                continue
            bbs = sorted(s0.backbone.unique())
            for metric, lab in (("target_recall_mean", "rare-class recall (test)"), ("macro_f1_mean", "macro-F1 (test)")):
                fig, axes = plt.subplots(1, len(bbs), figsize=(5.2 * len(bbs), 4.2), squeeze=False)
                for ax, bb in zip(axes[0], bbs):
                    for arm in sorted(s0.arm.unique(), key=lambda a: (len(a), a)):
                        s = s0[(s0.arm == arm) & (s0.backbone == bb)].sort_values("generation")
                        if s.empty:
                            continue
                        ax.plot(s.generation, s[metric], "-o", ms=3.5, label=arm, color=colors.get(arm))
                        if metric == "target_recall_mean":
                            ax.fill_between(s.generation, s.ci95_low, s.ci95_high, alpha=0.15, color=colors.get(arm))
                    bcol = "target_recall_mean" if metric == "target_recall_mean" else "macro_f1_mean"
                    bl = summ[(summ.dataset == ds) & (summ.arm == "baseline") & (summ.backbone == bb)]
                    if len(bl):
                        ax.axhline(float(bl[bcol].iloc[0]), ls="--", color="#555", lw=1, label=f"baseline ({B} real)")
                    rf = summ[(summ.dataset == ds) & (summ.arm == "realfull") & (summ.backbone == bb)]
                    if len(rf):
                        ax.axhline(float(rf[bcol].iloc[0]), ls=":", color="#999", lw=1, label="all real (reference)")
                    ax.set_title(bb)
                    ax.set_xlabel("generation")
                    ax.set_ylabel(lab)
                    ax.set_xticks(range(1, G + 1))
                    ax.set_ylim(-0.02, 1.02)
                    ax.grid(alpha=0.25)
                hl = {}
                for ax in axes[0]:
                    for h, l in zip(*ax.get_legend_handles_labels()):
                        hl.setdefault(l, h)
                fig.legend(list(hl.values()), list(hl.keys()), loc="center right", frameon=False, fontsize=8)
                fig.subplots_adjust(right=0.86, top=0.84, bottom=0.14, wspace=0.28)
                fig.suptitle(f"{ds} - generator {gen}")
                save(fig, f"{ds}_{gen}_{metric.replace('_mean', '')}_vs_generation")

    if len(syn):
        for ds in sorted(syn.ds.unique()):
            for gen in sorted(syn[syn.ds == ds].gen.unique()):
                s0 = syn[(syn.ds == ds) & (syn.gen == gen)]
                fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
                for ax, (col, lab, floor) in zip(axes, [
                        ("kid_dino", "KID (DINOv2) vs real", "kid_dino_real_floor"),
                        ("fid_inc", "FID (Inception) vs real", None),
                        ("diversity", "within-class diversity", "diversity_real"),
                        ("copy_rate", "near-copy rate of seeds", None)]):
                    for ch in sorted(s0.chain.unique()):
                        s = s0[s0.chain == ch].groupby("generation")[col].agg(["mean", "std"]).reset_index()
                        ax.errorbar(s.generation, s["mean"], yerr=s["std"].fillna(0), fmt="-o", ms=3.5,
                                    capsize=2, label=ch)
                    if floor:
                        fv = s0[floor].mean()
                        ax.axhline(fv, ls="--", color="#555", lw=1,
                                   label="real vs real" if col == "kid_dino" else "real images")
                    ax.set_xlabel("generation")
                    ax.set_title(lab)
                    ax.grid(alpha=0.25)
                axes[0].legend(frameon=False, fontsize=8)
                fig.suptitle(f"Generator drift - {ds}, {gen} (chains: gs = synthetic only, ga<b> = b real anchors, "
                             f"acc = accumulate, nr = no recursion)")
                save(fig, f"{ds}_{gen}_generator_metrics")

    if len(sweep) and sweep.final_recall.notna().any():
        fig, ax = plt.subplots(figsize=(6, 4.2))
        for bb in sweep.backbone.unique():
            s = sweep[sweep.backbone == bb]
            ax.errorbar(s.anchor_b, s.final_recall,
                        yerr=[s.final_recall - s.final_ci_low, s.final_ci_high - s.final_recall],
                        fmt="-o", capsize=3, label=f"generation {G} recall ({bb})")
            ax.plot(s.anchor_b, s.auc_mean_recall, "--s", label=f"mean recall gen 1-{G} ({bb})")
            if "real_only_recall" in s and s.real_only_recall.notna().any():
                q = s[s.real_only_recall.notna()]
                ax.errorbar(q.anchor_b, q.real_only_recall,
                            yerr=[q.real_only_recall - q.real_only_ci_low, q.real_only_ci_high - q.real_only_recall],
                            fmt=":^", capsize=3, color="#555", label=f"b real images only, no synthetic ({bb})")
        bl = base_of("plantdoc", cfg["sweep_backbones"][0])
        ax.axhline(bl, ls=":", color="#555", label="baseline")
        ax.set_xlabel("real anchor images per class (b)")
        ax.set_ylabel("rare-class recall")
        ax.set_title("Real images per class: mixed with synthetic vs. real only")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        save(fig, "anchor_sweep")

    # per-class recall heatmap and confusion matrices (final generation, main generator, plantdoc)
    info = plan.ds_info["plantdoc"]
    bb0 = cfg["screen_backbone"]
    d = dfc[(dfc.ds == "plantdoc") & (dfc.gen == main_gen) & (dfc.generation == G) & (dfc.backbone == bb0)]
    if len(d):
        piv = d.groupby(["arm", "cls"]).recall.mean().unstack()
        fig, ax = plt.subplots(figsize=(1.6 * piv.shape[1] + 2, 0.5 * piv.shape[0] + 2))
        im = ax.imshow(piv.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels(piv.columns, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(piv.shape[0]))
        ax.set_yticklabels(piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if v < 0.5 else "black")
        fig.colorbar(im, ax=ax)
        ax.set_title(f"Per-class recall at generation {G} ({main_gen}, {bb0})")
        save(fig, "per_class_recall_final_generation")
    for arm in ("A", "B", "baseline"):
        rows = [r for r in plan.clf_rows if r["ds"] == "plantdoc" and r["arm"] == arm
                and r["backbone"] == bb0 and (arm == "baseline" or (r["gen"] == main_gen and r["generation"] == G))]
        cms = [read_json(Path(plan.jobs[r["job"]]["out"]) / "result.json") for r in rows]
        cms = [np.array(c["test"]["confusion"]) for c in cms if c]
        if not cms:
            continue
        cm = sum(cms).astype(float)
        cmn = cm / np.maximum(1, cm.sum(1, keepdims=True))
        np.savetxt(T / f"confusion_{arm}.csv", cm, fmt="%d", delimiter=",")
        tix = [info["classes"].index(t) for t in info["targets"]]
        fig, ax = plt.subplots(figsize=(11, 4))
        sub = cmn[tix]
        ax.imshow(sub, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_yticks(range(len(tix)))
        ax.set_yticklabels(info["targets"], fontsize=8)
        ax.set_xticks(range(len(info["classes"])))
        ax.set_xticklabels(info["classes"], rotation=90, fontsize=6)
        ax.set_xlabel("predicted class")
        ax.set_title(f"Where target images go - arm {arm}" + ("" if arm == "baseline" else f", generation {G}"))
        save(fig, f"confusion_targets_{arm}")

    # sample grids (replicate 0) for each chain of the main generator
    try:
        from PIL import Image
        for (ds, gen), s0 in pd.DataFrame(plan.syn_rows).groupby(["ds", "gen"]):
            s0 = s0[s0.r == 0]
            for ch in sorted(s0.chain.unique()):
                s = s0[s0.chain == ch].sort_values("generation")
                tg = plan.ds_info[ds]["targets"]
                fig, axes = plt.subplots(len(tg), len(s), figsize=(2.2 * len(s), 2.2 * len(tg)), squeeze=False)
                for j, (_, row) in enumerate(s.iterrows()):
                    for i in range(len(tg)):
                        ax = axes[i][j]
                        pth = Path(plan.jobs[row["sample"]]["out"]) / "img" / f"c{i}_0000.png"
                        if pth.exists():
                            ax.imshow(Image.open(pth).convert("RGB"))
                        ax.set_xticks([]); ax.set_yticks([])
                        if i == 0:
                            ax.set_title(f"gen {row['generation']}", fontsize=9)
                        if j == 0:
                            ax.set_ylabel(tg[i][:22], fontsize=8)
                fig.suptitle(f"{ds} {gen} chain '{ch}' (replicate 0, same seed per column)")
                save(fig, f"samples_{ds}_{gen}_{ch}")
    except Exception as e:
        warn(f"sample grids skipped: {e}")

    # ---- expert packet
    try:
        expert_packet(ctx, plan, main_gen)
    except Exception as e:
        warn(f"expert packet skipped: {e}")

    # ---- report
    key = summ[(summ.dataset == "plantdoc") & (summ.generator.isin([main_gen, "-"])) &
               (summ.backbone == bb0) & (summ.generation.isin([0, 1, G]))]
    if "diff_vs_baseline" not in key:
        key = key.assign(diff_vs_baseline=float("nan"), diff_base_ci95_low=float("nan"),
                         diff_base_ci95_high=float("nan"))
    lines = [f"# Results report - {cfg['run_name']}", "",
             f"Generated {time.strftime('%c')} by pipeline v{PIPELINE_VERSION}.", "",
             f"Main generator: **{main_gen}**; also run: {', '.join(s['name'] for s in selected[1:]) or 'none'}.",
             f"Replicates: {cfg['replicates']} (new split + new generator seeds each); classifier seeds per "
             f"replicate: {len(cfg['classifier']['seeds'])}; generations: {G}; budget: {B} real images per target.",
             "", f"## Key numbers (PlantDoc, {bb0}, test split, 95% bootstrap CI over test images)", "",
             "| arm | generation | target recall | 95% CI | macro-F1 | diff vs B [95% CI] | diff vs baseline [95% CI] |",
             "|---|---|---|---|---|---|---|"]
    for _, r in key.sort_values(["arm", "generation"]).iterrows():
        dv = (f"{r['diff_vs_B']:+.3f} [{r['diff_ci95_low']:+.3f}, {r['diff_ci95_high']:+.3f}]"
              if "diff_vs_B" in r and pd.notna(r.get("diff_vs_B")) else "")
        db = (f"{r['diff_vs_baseline']:+.3f} [{r['diff_base_ci95_low']:+.3f}, {r['diff_base_ci95_high']:+.3f}]"
              if pd.notna(r.get("diff_vs_baseline")) else "")
        lines.append(f"| {r['arm']} | {r['generation']} | {r['target_recall_mean']:.3f} | "
                     f"[{r['ci95_low']:.3f}, {r['ci95_high']:.3f}] | {r['macro_f1_mean']:.3f} | {dv} | {db} |")
    lines += ["", "## Arms", "",
              "- baseline: 30 real images per target, no synthetic data.",
              "- realfull: all real training images (reference ceiling).",
              "- A: generator trained on synthetic only; classifier gets 100 synthetic per target.",
              "- B: generator gets 30 real + synthetic; classifier gets 30 real + 70 synthetic.",
              "- C: generator synthetic only; classifier 30 real + 70 synthetic (classifier anchoring only).",
              "- D: generator 30 real + synthetic; classifier 100 synthetic (generator anchoring only).",
              "- NR: no recursion: every generation sampled again from the generation-0 generator.",
              "- ACC: accumulate: generator trains on real + all earlier synthetic; classifier 30 real + 70 "
              "synthetic drawn from all generations.",
              f"- SWb: anchor sweep with b real images (b in {cfg['anchor_sweep']}); b=0 is A and b={B} is B.",
              f"- ROb: control with only b real images per target and no synthetic images (b in {cfg['anchor_sweep']}).",
              "- Mixed model: fitted on generations 2-5; generation 1 is the shared start of the arms.",
              "", "## Files", "", "- tables/: all numbers (CSV), mixed_model.txt, generator_screening.csv",
              "- figures/: PNG + PDF figures", "- expert_packet/: blinded images + rating form for the plant "
              "pathologist (the answer key is in expert_packet_KEY/, do not send it)",
              "- data_report/: dataset inspection (classes, counts, bad images, duplicates, text files)",
              "- logs/: run log, GPU monitor, failed jobs"]
    fails = list((ctx.results / "logs").glob("failed_*.json"))
    if fails:
        lines += ["", "## Failed jobs", ""]
        for f in fails:
            lines.append(f"- {f.name}: {len(read_json(f, {}))} jobs (see file)")
    atomic_write_text(ctx.results / "REPORT.md", "\n".join(lines))
    log(f"Analysis written to {ctx.results}")
    return {"n_runs": len(df)}
