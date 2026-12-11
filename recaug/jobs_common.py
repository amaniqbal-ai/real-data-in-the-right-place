"""Helpers shared by the GPU worker jobs."""
from __future__ import annotations

import io
import os
from pathlib import Path

from .config import TINY
from .utils import read_json, write_json
from .data import _read_csv


class OOMError(RuntimeError):
    pass


def _device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if TINY:
        return torch.device("cpu")
    raise RuntimeError("CUDA is not available inside the worker process.")


def _amp_dtype(dev):
    import torch
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


def _model_info(J, name):
    mi = read_json(Path(J["models_dir"]) / name / "model_info.json")
    if not mi or not mi.get("ok"):
        raise RuntimeError(f"model '{name}' is not available (download job missing or failed)")
    return mi


def _targets_from_split(split_csv, data_dir):
    rows = _read_csv(Path(split_csv))
    for r in rows:
        for k in ("path", "cache"):
            if data_dir and not os.path.isabs(r[k]):
                r[k] = str(Path(data_dir) / r[k])
        r["y"] = int(r["y"]); r["target"] = int(r["target"]); r["seed_rank"] = int(r["seed_rank"])
        r["id"] = int(r["id"])
    return rows


class DamagedInput(RuntimeError):
    """Synthetic images were damaged on disk; their generation job has been re-opened."""


def _syn_files(J, syn_spec, n_targets):
    """syn_spec: list of [sample_job_id, [indices]] -> list of (path, tidx).
    Every image is checked. Damaged/missing images are deleted, their generation job is re-opened
    (DONE.json removed) and DamagedInput is raised, so the scheduler regenerates them and retries."""
    out, reopen = [], {}
    for sid, idxs in syn_spec:
        d = Path(J["jobs_dir"]) / sid / "img"
        for t in range(n_targets):
            for i in idxs:
                p = d / f"c{t}_{i:04d}.png"
                if not _png_ok(p, delete_bad=True):
                    reopen.setdefault(sid, []).append(p.name)
                out.append((str(p), t))
    if reopen:
        for sid in reopen:
            for f in ("DONE.json", "VERIFIED.json"):
                try:
                    (Path(J["jobs_dir"]) / sid / f).unlink()
                except Exception:
                    pass
        write_json(Path(J["out"]) / "damaged_inputs.json", reopen)
        raise DamagedInput(f"damaged/missing synthetic images, regenerating: {reopen}")
    return out




def _png_ok(path, delete_bad=False) -> bool:
    """True if the image exists and can be fully decoded. Optionally deletes a damaged file."""
    path = Path(path)
    if not path.exists():
        return False
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        if delete_bad:
            try:
                path.unlink()
            except Exception:
                pass
        return False


def _save_png_safely(img, fn: Path) -> None:
    """Write to a temp file, flush it to disk, check it, then rename (survives crashes / power cuts)."""
    tmp = Path(str(fn) + ".tmp.png")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with open(tmp, "wb") as f:
        f.write(buf.getvalue())
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    if not _png_ok(tmp):
        raise IOError(f"written image failed verification: {tmp}")
    os.replace(tmp, fn)
