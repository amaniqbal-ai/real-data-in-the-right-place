"""Classifier training and evaluation job."""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

from .config import TINY
from .utils import log, write_json
from .jobs_common import _amp_dtype, _syn_files, _targets_from_split


def _load_rgb_tensor(paths, size, threads=16):
    import numpy as np
    import torch
    from PIL import Image, ImageFile
    from concurrent.futures import ThreadPoolExecutor
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    def one(pth):
        with Image.open(pth) as im:
            im = im.convert("RGB")
            if im.size != (size, size):
                w, h = im.size
                s = size / min(w, h)
                im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
                w, h = im.size
                l, t = (w - size) // 2, (h - size) // 2
                im = im.crop((l, t, l + size, t + size))
            return np.asarray(im, dtype=np.uint8)
    with ThreadPoolExecutor(threads) as ex:
        arrs = list(ex.map(one, paths))
    return torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous()


def _metrics_from_preds(y, pred, n_cls, target_ids):
    import numpy as np
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    predicted = cm.sum(0).astype(float)
    rec = np.divide(tp, support, out=np.full(n_cls, np.nan), where=support > 0)
    prec = np.divide(tp, predicted, out=np.zeros(n_cls), where=predicted > 0)
    f1 = np.where(np.nan_to_num(rec) + prec > 0, 2 * np.nan_to_num(rec) * prec /
                  np.maximum(1e-12, np.nan_to_num(rec) + prec), 0.0)
    present = support > 0
    return {
        "accuracy": float(tp.sum() / max(1, cm.sum())),
        "macro_f1": float(f1[present].mean()),
        "target_recall": float(np.nanmean(rec[target_ids])),
        "per_class_recall": [None if np.isnan(v) else float(v) for v in rec],
        "per_class_f1": [float(v) for v in f1],
        "confusion": cm.tolist(),
    }


def job_clf(J, dev):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import timm
    from torchvision.ops import roi_align
    cfg, p = J["cfg"], J["params"]
    cc = cfg["classifier"]
    seed = p["seed"]
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rows = _targets_from_split(J["split_csv"], J["data_dir"])
    classes = J["classes"]
    targets = J["targets"]
    tid = [classes.index(t) for t in targets]
    tr = [r for r in rows if r["split"] == "train" and
          (not r["target"] or p["real_k"] == "all" or r["seed_rank"] < p["real_k"])]
    syn = _syn_files(J, p["syn"], len(targets)) if p["syn"] else []
    S = cc["img_cache"]
    x_tr = _load_rgb_tensor([r["cache"] for r in tr] + [s for s, _ in syn], S)
    y_tr = torch.tensor([r["y"] for r in tr] + [tid[t] for _, t in syn])
    evals = {}
    for split in ("val", "test"):
        er = [r for r in rows if r["split"] == split]
        evals[split] = (_load_rgb_tensor([r["cache"] for r in er], S), np.array([r["y"] for r in er]))
    log(f"classifier {p['backbone']} seed {seed}: train {len(tr)} real + {len(syn)} synthetic")

    bb = cc["backbones"][p["backbone"]]
    kw = {"img_size": cc["crop"]} if "vit" in bb["timm"] else {}
    model = timm.create_model(bb["timm"], pretrained=not TINY, num_classes=len(classes), **kw)
    dcfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(dcfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(dcfg["std"], device=dev).view(1, 3, 1, 1)
    model = model.to(dev)
    if "vit" not in bb["timm"] and dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    amp = _amp_dtype(dev)
    bs = max(8, cc["batch"] // (2 ** J.get("oom_level", 0)))
    x_tr = x_tr.to(dev)
    y_tr = y_tr.to(dev)
    N = len(y_tr)
    steps_ep = max(1, math.ceil(N / bs))
    total = steps_ep * cc["epochs"]
    warm = steps_ep * cc["warmup_epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=bb["lr"], weight_decay=cc["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    crop = cc["crop"]
    g = torch.Generator(device=dev).manual_seed(seed)

    def augment(xb):
        B = xb.shape[0]
        x = xb.float() / 255.0
        u = lambda a, b: torch.empty(B, device=dev).uniform_(a, b, generator=g)
        area = S * S * u(0.35, 1.0)
        ar = torch.exp(u(math.log(3 / 4), math.log(4 / 3)))
        w = torch.sqrt(area * ar).clamp(max=S)
        h = torch.sqrt(area / ar).clamp(max=S)
        x0 = u(0, 1) * (S - w)
        y0 = u(0, 1) * (S - h)
        boxes = torch.stack([torch.arange(B, device=dev, dtype=torch.float32), x0, y0, x0 + w, y0 + h], 1)
        x = roi_align(x, boxes, output_size=(crop, crop), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        fh = (u(0, 1) < 0.5).view(B, 1, 1, 1)
        x = torch.where(fh, x.flip(3), x)
        fv = (u(0, 1) < 0.5).view(B, 1, 1, 1)
        x = torch.where(fv, x.flip(2), x)
        x = x * u(0.8, 1.2).view(B, 1, 1, 1)
        m = x.mean((1, 2, 3), keepdim=True)
        x = (x - m) * u(0.8, 1.2).view(B, 1, 1, 1) + m
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = (x - gray) * u(0.8, 1.2).view(B, 1, 1, 1) + gray
        return (x.clamp(0, 1) - mean) / std

    t0 = time.time()
    model.train()
    for ep in range(cc["epochs"]):
        perm = torch.randperm(N, device=dev, generator=g)
        for k in range(steps_ep):
            ib = perm[k * bs:(k + 1) * bs]
            if len(ib) < 2:
                continue
            xb = augment(x_tr[ib])
            if "vit" not in bb["timm"] and dev.type == "cuda":
                xb = xb.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=dev.type, dtype=amp, enabled=amp is not None):
                loss = F.cross_entropy(model(xb).float(), y_tr[ib], label_smoothing=cc["label_smoothing"])
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite classifier loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    del x_tr
    model.eval()
    res = {"backbone": p["backbone"], "seed": seed, "n_train_real": len(tr), "n_train_syn": len(syn),
           "train_seconds": round(time.time() - t0, 1)}
    o = (S - crop) // 2
    for split, (xe, ye) in evals.items():
        preds = []
        with torch.no_grad():
            for k in range(0, len(ye), 128):
                xb = xe[k:k + 128].to(dev).float() / 255.0
                xb = (xb[:, :, o:o + crop, o:o + crop] - mean) / std
                with torch.autocast(device_type=dev.type, dtype=amp, enabled=amp is not None):
                    preds.append(model(xb).float().argmax(1).cpu())
        pr = torch.cat(preds).numpy()
        m = _metrics_from_preds(ye, pr, len(classes), tid)
        m["y"] = ye.tolist()
        m["pred"] = pr.tolist()
        res[split] = m
    log(f"   test target recall {res['test']['target_recall']:.3f}  macro-F1 {res['test']['macro_f1']:.3f}")
    write_json(Path(J["out"]) / "result.json", res)
    return {"test_target_recall": res["test"]["target_recall"], "val_target_recall": res["val"]["target_recall"]}
