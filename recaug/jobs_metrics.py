"""Generator metrics: KID, FID, diversity and near-copy rate."""
from __future__ import annotations

from pathlib import Path

from .config import TINY
from .utils import read_json, warn, write_json
from .jobs_common import _syn_files, _targets_from_split
from .jobs_classifier import _load_rgb_tensor


def _feature_nets(cfg, dev):
    import torch
    import timm
    from torchvision.models import inception_v3, Inception_V3_Weights
    if TINY:
        inc = inception_v3(weights=None, aux_logits=True, init_weights=False)
    else:
        inc = inception_v3(weights=Inception_V3_Weights.DEFAULT, aux_logits=True)
    inc.fc = torch.nn.Identity()
    inc = inc.eval().to(dev)
    dino = timm.create_model(cfg["metrics"]["dino"], pretrained=not TINY, num_classes=0, img_size=224)
    dino = dino.eval().to(dev)
    return inc, dino


def _features(nets, paths, dev, batch=64):
    import torch
    import torch.nn.functional as F
    inc, dino = nets
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    fi, fd = [], []
    for k in range(0, len(paths), batch):
        x = _load_rgb_tensor(paths[k:k + batch], 256).to(dev).float() / 255.0
        with torch.no_grad():
            a = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
            fi.append(inc((a - mean) / std).float().cpu())
            b = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            fd.append(dino((b - mean) / std).float().cpu())
    return torch.cat(fi).numpy().astype("float64"), torch.cat(fd).numpy().astype("float64")


def kid(a, b, n_sub=50, size=100, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    m = min(size, len(a), len(b))
    if m < 2:
        return float("nan")
    d = a.shape[1]
    vals = []
    for _ in range(n_sub):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals))


def fid(a, b):
    import numpy as np
    from scipy import linalg
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    try:
        mu1, mu2 = a.mean(0), b.mean(0)
        s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
        covmean = linalg.sqrtm(s1 @ s2)
        if isinstance(covmean, tuple):
            covmean = covmean[0]
        covmean = np.real(covmean)
        return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))
    except Exception as e:
        warn(f"FID computation failed ({e}); recorded as NaN")
        return float("nan")


def _l2n(x):
    import numpy as np
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def _diversity(f):
    import numpy as np
    if len(f) < 2:
        return float("nan")
    x = _l2n(f)
    s = x @ x.T
    n = len(x)
    return float(1 - (s.sum() - np.trace(s)) / (n * (n - 1)))


def job_realfeat(J, dev):
    import numpy as np
    cfg = J["cfg"]
    rows = _targets_from_split(J["split_csv"], J["data_dir"])
    targets = J["targets"]
    ref = [r for r in rows if r["target"] and r["split"] in ("train", "val")]
    nets = _feature_nets(cfg, dev)
    fi, fd = _features(nets, [r["path"] for r in ref], dev)
    t = np.array([targets.index(r["class"]) for r in ref])
    sr = np.array([r["seed_rank"] for r in ref])
    np.savez(Path(J["out"]) / "real.npz", inc=fi, dino=fd, t=t, seed_rank=sr)
    # noise floor: real vs real (random class-stratified halves, repeated)
    rng = np.random.default_rng(0)
    floors_i, floors_d = [], []
    for rep in range(5):
        a_idx, b_idx = [], []
        for c in range(len(targets)):
            ids = np.where(t == c)[0]
            rng.shuffle(ids)
            a_idx += list(ids[: len(ids) // 2]); b_idx += list(ids[len(ids) // 2:])
        mk = cfg["metrics"]
        floors_i.append(kid(fi[a_idx], fi[b_idx], mk["kid_subsets"], mk["kid_subset_size"], rep))
        floors_d.append(kid(fd[a_idx], fd[b_idx], mk["kid_subsets"], mk["kid_subset_size"], rep))
    div_real = float(np.nanmean([_diversity(fd[t == c]) for c in range(len(targets))]))
    # copy-check reference: held-out real (non-seed) vs seeds of the same class
    budget = cfg["budget"]
    sims = []
    for c in range(len(targets)):
        seeds = _l2n(fd[(t == c) & (sr >= 0) & (sr < budget)])
        held = _l2n(fd[(t == c) & ~((sr >= 0) & (sr < budget))])
        if len(seeds) and len(held):
            sims += list((held @ seeds.T).max(1))
    thr = float(np.percentile(sims, 95)) if sims else float("nan")
    out = {"kid_inc_real_floor": float(np.nanmean(floors_i)), "kid_dino_real_floor": float(np.nanmean(floors_d)),
           "diversity_real": div_real, "copy_threshold_p95": thr,
           "real_nn_sim_mean": float(np.mean(sims)) if sims else float("nan"), "n_ref": len(ref)}
    write_json(Path(J["out"]) / "realfeat.json", out)
    return out


def job_metrics(J, dev):
    import numpy as np
    cfg, p = J["cfg"], J["params"]
    targets = J["targets"]
    syn = _syn_files(J, [[p["sample_job"], list(range(p["n"]))]], len(targets))
    rf = np.load(Path(J["jobs_dir"]) / p["realfeat_job"] / "real.npz")
    ref = read_json(Path(J["jobs_dir"]) / p["realfeat_job"] / "realfeat.json")
    nets = _feature_nets(cfg, dev)
    fi, fd = _features(nets, [s for s, _ in syn], dev)
    ts = np.array([t for _, t in syn])
    mk = cfg["metrics"]
    budget = cfg["budget"]
    out = {"n_syn": len(syn),
           "kid_inc": kid(rf["inc"], fi, mk["kid_subsets"], mk["kid_subset_size"]),
           "kid_dino": kid(rf["dino"], fd, mk["kid_subsets"], mk["kid_subset_size"]),
           "fid_inc": fid(rf["inc"], fi),
           "diversity": float(np.nanmean([_diversity(fd[ts == c]) for c in range(len(targets))]))}
    out.update({k: ref[k] for k in ("kid_inc_real_floor", "kid_dino_real_floor", "diversity_real")})
    maxs = []
    per = {}
    for c in range(len(targets)):
        seeds = _l2n(rf["dino"][(rf["t"] == c) & (rf["seed_rank"] >= 0) & (rf["seed_rank"] < budget)])
        sc = _l2n(fd[ts == c])
        if len(seeds) and len(sc):
            mx = (sc @ seeds.T).max(1)
            maxs += list(mx)
        per[targets[c]] = {"kid_dino": kid(rf["dino"][rf["t"] == c], fd[ts == c], mk["kid_subsets"],
                                           mk["kid_subset_size"], c),
                           "diversity": _diversity(fd[ts == c])}
    maxs = np.array(maxs)
    out["copy_rate"] = float((maxs > ref["copy_threshold_p95"]).mean()) if len(maxs) else float("nan")
    out["nn_sim_to_seeds"] = float(maxs.mean()) if len(maxs) else float("nan")
    out["real_nn_sim_mean"] = ref["real_nn_sim_mean"]
    out["per_class"] = per
    write_json(Path(J["out"]) / "metrics.json", out)
    return {k: out[k] for k in ("kid_dino", "copy_rate")}
