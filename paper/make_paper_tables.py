"""
Tables and figures of the paper that are not written by the pipeline itself.

  * real-only comparison (Table 5): recall with b real images alone, and the paired gain from adding
    synthetic images at generation 1 and generation 5 (b = 5, 10, 20, 30; ResNet-50, PlantDoc, SD 1.5)
  * Figure 5: anchor sweep with the real-only control
  * Supplementary material 3: all result tables in one Excel workbook

Usage:
    python paper/make_paper_tables.py --results work/results --out paper_outputs
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BUDGETS = (5, 10, 20, 30)
BOOT_ITERS = 5000
BOOT_SEED = 0


def _budget_of(arm: str) -> int:
    if arm in ("B", "baseline"):
        return 30
    return int(arm[2:])


def paired_differences(runs: pd.DataFrame, generator: str = "sd15", backbone: str = "resnet50",
                       dataset: str = "plantdoc") -> pd.DataFrame:
    """Recall with synthetic images minus recall with the same real images alone, paired by split and seed.
    Intervals: percentile bootstrap over the paired runs."""
    d = runs[(runs.ds == dataset) & (runs.backbone == backbone)]
    d = d.drop_duplicates(["arm", "gen", "generation", "r", "seed"])

    real = d[d.arm.str.startswith("RO") | (d.arm == "baseline")].copy()
    real["b"] = real.arm.map(_budget_of)
    real = real.set_index(["b", "r", "seed"]).test_target_recall

    syn = d[(d.gen == generator) & (d.arm.str.startswith("SW") | (d.arm == "B"))].copy()
    syn["b"] = syn.arm.map(_budget_of)

    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for b in BUDGETS:
        r_only = real.loc[b]
        row = {"real_images": b, "real_only": r_only.mean(), "n_runs": len(r_only)}
        for g in (1, 5):
            s = syn[(syn.b == b) & (syn.generation == g)].set_index(["b", "r", "seed"]).test_target_recall
            diff = (s - real.loc[s.index]).dropna().to_numpy()
            boot = diff[rng.integers(0, len(diff), (BOOT_ITERS, len(diff)))].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            row.update({f"gen{g}_recall": s.mean(), f"gen{g}_gain": diff.mean(),
                        f"gen{g}_gain_ci_low": lo, f"gen{g}_gain_ci_high": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def anchor_sweep_figure(summary: pd.DataFrame, out: Path, generator: str = "sd15") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summary[(summary.dataset == "plantdoc") & (summary.backbone == "resnet50")]

    def point(arm, gen, generation):
        r = s[(s.arm == arm) & (s.generator == gen) & (s.generation == generation)].iloc[0]
        return r.target_recall_mean, r.ci95_low, r.ci95_high

    syn_arm = {0: "A", 5: "SW5", 10: "SW10", 20: "SW20", 30: "B"}
    real_arm = {5: "RO5", 10: "RO10", 20: "RO20", 30: "baseline"}
    syn_x = (0,) + BUDGETS
    lines = [
        ("b real + synthetic, generation 1", "#257de0", "o", "-", syn_x,
         [point(syn_arm[b], generator, 1) for b in syn_x]),
        ("b real + synthetic, generation 5", "#f47230", "s", "-", syn_x,
         [point(syn_arm[b], generator, 5) for b in syn_x]),
        ("b real only (no synthetic)", "#3a3a3a", "^", "--", BUDGETS,
         [point(real_arm[b], "-", 0) for b in BUDGETS]),
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for label, color, marker, ls, xs, pts in lines:
        m = np.array([p[0] for p in pts])
        err = np.array([[p[0] - p[1] for p in pts], [p[2] - p[0] for p in pts]])
        ax.errorbar(xs, m, yerr=err, color=color, marker=marker, ls=ls, lw=2, ms=7, capsize=3,
                    mec="white", mew=1, label=label)
    ax.set_xticks(syn_x)
    ax.set_xlabel("Real images per rare disease (b)")
    ax.set_ylabel("Rare-class recall (test)")
    ax.set_ylim(-0.03, 0.85)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(colors="#333333")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig5_anchor_sweep.png", dpi=300)
    fig.savefig(out / "fig5_anchor_sweep.pdf")
    plt.close(fig)


SUPPLEMENT_SHEETS = [
    ("summary_by_condition", "summary_by_condition",
     "Mean rare-class recall, SD, 95% CI and macro-F1 per dataset, generator, arm, generation and classifier"),
    ("anchor_sweep", "anchor_sweep", "Anchor sweep (5/10/20/30 real images) with real-only controls"),
    ("auc_time_to_failure", "auc_and_time_to_failure", "Area under the recall curve and decline from generation 1"),
    ("auc_ttf_per_run", "auc_and_time_to_failure_per_run", "Same, per replicate and seed"),
    ("generator_metrics", "generator_metrics", "KID, FID, diversity and near-copy rate per generation and chain"),
    ("generator_screening", "generator_screening", "Screening of the seven generators (validation split)"),
    ("classifier_runs", "classifier_runs", "Every classifier run: recall, macro-F1 and accuracy"),
    ("per_class_recall", "per_class_recall", "Recall of every class in every run"),
    ("confusion_baseline", "confusion_baseline", "Confusion matrix, baseline (rows = true, columns = predicted)"),
    ("confusion_A", "confusion_A", "Confusion matrix, arm A, final generation"),
    ("confusion_B", "confusion_B", "Confusion matrix, arm B, final generation"),
    ("mixed_model", "mixed_model", "Linear mixed-model output, generations 2-5"),
]

ARM_CODES = [
    ("baseline", "30 real images per rare class"), ("realfull", "all real images"),
    ("A", "synthetic only, no real anchor"), ("B", "real images anchor generator and classifier"),
    ("C", "real images anchor the classifier only"), ("D", "real images anchor the generator only"),
    ("NR", "no recursion: generator always trained on real images"), ("ACC", "accumulate all generations"),
    ("SW5/10/20", "anchor sweep with 5/10/20 real images"), ("RO5/10/20", "real-only control with 5/10/20 images"),
]


def supplementary_workbook(tables: Path, out: Path) -> None:
    path = out / "Supplementary_material_3.xlsx"
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame({"Supplementary material 3": [
            "Complete result tables: recursive synthetic augmentation of rare plant-disease classes.",
            "Datasets: plantdoc, plantvillage. Classifiers: resnet50, efficientnet_b0, vit_small. "
            "3 replicates x 3 seeds."]}).to_excel(xw, sheet_name="README", index=False)
        pd.DataFrame(SUPPLEMENT_SHEETS, columns=["Sheet", "File", "Content"]).drop(columns="File") \
            .to_excel(xw, sheet_name="README", index=False, startrow=4)
        pd.DataFrame(ARM_CODES, columns=["Code", "Meaning"]) \
            .to_excel(xw, sheet_name="README", index=False, startrow=len(SUPPLEMENT_SHEETS) + 7)
        for sheet, stem, _ in SUPPLEMENT_SHEETS:
            if stem == "mixed_model":
                txt = (tables / "mixed_model.txt").read_text(encoding="utf-8").splitlines()
                pd.DataFrame({"output": txt}).to_excel(xw, sheet_name=sheet, index=False)
            elif stem.startswith("confusion"):
                pd.read_csv(tables / f"{stem}.csv", header=None).to_excel(xw, sheet_name=sheet, index=False,
                                                                          header=False)
            else:
                pd.read_csv(tables / f"{stem}.csv").to_excel(xw, sheet_name=sheet, index=False)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="work/results", help="results folder of the pipeline")
    ap.add_argument("--out", default="paper_outputs")
    a = ap.parse_args()
    tables = Path(a.results) / "tables"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = pd.read_csv(tables / "classifier_runs.csv")
    diff = paired_differences(runs)
    diff.to_csv(out / "table5_real_only_comparison.csv", index=False)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 160):
        print(diff.to_string(index=False))

    anchor_sweep_figure(pd.read_csv(tables / "summary_by_condition.csv"), out)
    supplementary_workbook(tables, out)


if __name__ == "__main__":
    main()
