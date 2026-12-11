"""Job graph: generator chains, experimental arms and classifier runs."""
from __future__ import annotations

import json

from .utils import seed32, sha1
from .context import Ctx
from .data import split_path


DS_SHORT = {"plantdoc": "pd", "plantvillage": "pv"}


class Plan:
    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.jobs: dict = {}
        self.clf_rows: list = []
        self.syn_rows: list = []
        self.ds_info: dict = {}

    def add(self, jid, kind, deps, params, *, ds=None, r=None, family=None, prio=(5, 0, 0)):
        if jid in self.jobs:
            return jid
        cfg = self.ctx.cfg
        slot_key = f"{kind}_{family}" if kind in ("lora", "sample") else kind
        spec = {"id": jid, "kind": kind, "deps": sorted(set(deps)), "params": params,
                "slots": cfg["job_slots"].get(slot_key, 1), "gpu": kind != "download",
                "out": str(self.ctx.jobs / jid), "jobs_dir": str(self.ctx.jobs),
                "models_dir": str(self.ctx.models_dir()), "data_dir": str(self.ctx.data), "prio": list(prio)}
        if ds is not None:
            info = self.ds_info[ds]
            spec.update(split_csv=str(split_path(self.ctx, ds, r)), targets=info["targets"],
                        classes=info["classes"], ds=ds, r=r)
        self.jobs[jid] = spec
        return jid


def add_download(plan: Plan, cand: dict) -> str:
    cfg = plan.ctx.cfg
    return plan.add(f"dl/{cand['name']}", "download", [],
                    {"name": cand["name"], "repo": cand["repo"], "family": cand["family"],
                     "fallback_vae": cfg["fallback_vae"][cand["family"]]}, prio=(0, 0, 0))


def add_aux(plan: Plan) -> str:
    cfg = plan.ctx.cfg
    names = sorted({b["timm"] for b in cfg["classifier"]["backbones"].values()} | {cfg["metrics"]["dino"]})
    return plan.add("dl/_aux", "download", [], {"name": "_aux", "timm_models": names}, prio=(0, 0, 0))


def add_realfeat(plan: Plan, ds: str, r: int) -> str:
    aux = add_aux(plan)
    return plan.add(f"{DS_SHORT[ds]}/r{r}/realfeat", "realfeat", [aux], {}, ds=ds, r=r, prio=(1, r, 0))


def build_chains(plan: Plan, ds: str, r: int, cand: dict, chains: set, need_nr: bool) -> dict:
    cfg = plan.ctx.cfg
    G, N, B = cfg["generations"], cfg["n_per_class"], cfg["budget"]
    g = cand["name"]
    fam = cand["family"]
    pre = f"{DS_SHORT[ds]}/r{r}/{g}"
    dl = add_download(plan, cand)
    rf = add_realfeat(plan, ds, r)
    lc, sc = cfg["lora"], cfg["sample"]

    def lora(jid, real_k, syn, ch, n):
        deps = [dl] + [s for s, _ in syn]
        return plan.add(jid, "lora", deps, {
            "model": g, "resolution": cand["resolution"], "real_k": real_k,
            "syn": [[s, list(ix)] for s, ix in syn], "steps": lc["steps"], "batch": lc["batch"],
            "lr": lc["lr"], "rank": lc["rank"], "alpha": lc["alpha"], "ckpt_every": lc["ckpt_every"],
            "seed": seed32(cfg["seed"], ds, r, g, ch, n)},
            ds=ds, r=r, family=fam, prio=(2, r, n))

    def sample(jid, lora_id, tag, n):
        sid = plan.add(jid, "sample", [dl, lora_id], {
            "model": g, "resolution": cand["resolution"], "lora_job": lora_id, "n": N,
            "steps": sc["steps"], "guidance": sc["guidance"], "batch": sc["batch"][fam],
            "seed_tag": f"{ds}|r{r}|{g}|{tag}"}, ds=ds, r=r, family=fam, prio=(2, r, n))
        plan.add(sid + "_m", "metrics", [sid, rf], {"sample_job": sid, "realfeat_job": rf, "n": N},
                 ds=ds, r=r, prio=(4, r, n))
        return sid

    L0 = lora(f"{pre}/root/L0", B, [], "root", 0)
    S1 = sample(f"{pre}/root/S1", L0, "root1", 1)
    S = {}
    for ch in chains:
        S[(ch, 1)] = S1
        for n in range(1, G):
            if ch == "gs":
                real_k, syn = 0, [(S[(ch, n)], range(N))]
            elif ch.startswith("ga"):
                b = int(ch[2:])
                real_k, syn = b, [(S[(ch, n)], range(N - b))]
            elif ch == "acc":
                real_k, syn = B, [(S[(ch, k)], range(N)) for k in range(1, n + 1)]
            else:
                raise ValueError(ch)
            L = lora(f"{pre}/{ch}/L{n}", real_k, syn, ch, n)
            S[(ch, n + 1)] = sample(f"{pre}/{ch}/S{n + 1}", L, f"{ch}{n + 1}", n + 1)
    if need_nr:
        S[("nr", 1)] = S1
        for n in range(2, G + 1):
            S[("nr", n)] = sample(f"{pre}/nr/S{n}", L0, f"nr{n}", n)
    S[("root", 1)] = S1
    for (ch, n), sid in S.items():
        if ch == "root":
            continue
        plan.syn_rows.append({"ds": ds, "r": r, "gen": g, "chain": ch, "generation": n,
                              "sample": sid, "metrics": sid + "_m"})
    return S


ARM_CHAIN = {"A": "gs", "C": "gs", "B": "ga{B}", "D": "ga{B}", "NR": "nr", "ACC": "acc"}


def arm_spec(cfg, arm, n, S):
    """Target-class training data of a classifier condition: (real_k, syn)."""
    N, B = cfg["n_per_class"], cfg["budget"]
    if arm == "baseline":
        return B, []
    if arm == "realfull":
        return "all", []
    if arm.startswith("RO"):                  # real-only control with b real images, no synthetic
        return int(arm[2:]), []
    if arm == "A":
        return 0, [(S[("gs", n)], range(N))]
    if arm == "C":
        return B, [(S[("gs", n)], range(N - B))]
    if arm == "B":
        return B, [(S[(f"ga{B}", n)], range(N - B))]
    if arm == "D":
        return 0, [(S[(f"ga{B}", n)], range(N))]
    if arm == "NR":
        return 0, [(S[("nr", n)], range(N))]
    if arm == "ACC":
        m = N - B
        per = [m // n + (1 if k < m % n else 0) for k in range(n)]
        return B, [(S[("acc", k + 1)], range(per[k])) for k in range(n) if per[k] > 0]
    if arm.startswith("SW"):
        b = int(arm[2:])
        return b, [(S[(f"ga{b}", n)], range(N - b))]
    raise ValueError(arm)


def add_clf(plan: Plan, ds, r, gen, arm, n, real_k, syn, backbones, seeds, prio_n=None):
    cfg = plan.ctx.cfg
    syn_l = [[s, list(ix)] for s, ix in syn]
    deps = [s for s, _ in syn_l] + [add_aux(plan)]
    for bb in backbones:
        for sd in seeds:
            key = json.dumps([ds, r, real_k, syn_l, bb, sd, cfg["classifier"]["epochs"]], sort_keys=True)
            jid = f"{DS_SHORT[ds]}/r{r}/clf/{bb}_s{sd}_{sha1(key, 12)}"
            plan.add(jid, "clf", deps, {"backbone": bb, "seed": sd, "real_k": real_k, "syn": syn_l},
                     ds=ds, r=r, prio=(5, r, n if prio_n is None else prio_n))
            rkey = (ds, r, gen, arm, n, bb, sd)
            if rkey in getattr(plan, "_row_keys", set()):
                continue
            if not hasattr(plan, "_row_keys"):
                plan._row_keys = set()
            plan._row_keys.add(rkey)
            plan.clf_rows.append({"ds": ds, "r": r, "gen": gen, "arm": arm, "generation": n,
                                  "backbone": bb, "seed": sd, "job": jid})


def plan_screening(plan: Plan, cands: list) -> None:
    cfg = plan.ctx.cfg
    ds, r = "plantdoc", 0
    bb, seeds = [cfg["screen_backbone"]], cfg["screen_seeds"]
    add_clf(plan, ds, r, "-", "baseline", 0, cfg["budget"], [], bb, seeds)
    for c in cands:
        S = build_chains(plan, ds, r, c, set(), False)
        add_clf(plan, ds, r, c["name"], "B", 1, cfg["budget"],
                [(S[("root", 1)], range(cfg["n_per_class"] - cfg["budget"]))], bb, seeds)


def plan_main(plan: Plan, selected: list) -> None:
    cfg = plan.ctx.cfg
    G, B = cfg["generations"], cfg["budget"]
    allbb = list(cfg["classifier"]["backbones"])
    seeds = cfg["classifier"]["seeds"]
    datasets = [("plantdoc", selected)]
    if cfg["dataset2"]["enabled"] and "plantvillage" in plan.ds_info:
        datasets.append(("plantvillage", selected[:1]))
    for ds, gens in datasets:
        for r in range(cfg["replicates"]):
            add_clf(plan, ds, r, "-", "baseline", 0, B, [], allbb, seeds)
            add_clf(plan, ds, r, "-", "realfull", 0, "all", [], allbb, seeds)
            if ds == "plantdoc" and cfg.get("real_only_controls", True):
                for b in cfg["anchor_sweep"]:
                    add_clf(plan, ds, r, "-", f"RO{b}", 0, b, [], allbb, seeds)
            for gi, cand in enumerate(gens):
                if ds != "plantdoc":
                    arms = list(cfg["dataset2_arms"])
                elif gi == 0:
                    arms = list(cfg["main_arms"]) + [f"SW{b}" for b in cfg["anchor_sweep"]]
                else:
                    arms = list(cfg["extra_generator_arms"])
                chains = set()
                for a in arms:
                    if a.startswith("SW"):
                        chains.add(f"ga{int(a[2:])}")
                    elif a != "NR":
                        chains.add(ARM_CHAIN[a].format(B=B))
                S = build_chains(plan, ds, r, cand, chains, "NR" in arms)
                for a in arms:
                    bbs = cfg["sweep_backbones"] if a.startswith("SW") else allbb
                    for n in range(1, G + 1):
                        real_k, syn = arm_spec(cfg, a, n, S)
                        add_clf(plan, ds, r, cand["name"], a, n, real_k, syn, bbs, seeds)
