"""GPU self-test and the worker entry point (one job per process)."""
from __future__ import annotations

import os
import time
import traceback
from pathlib import Path

from .utils import fmt_dur, log, read_json, write_json
from .jobs_common import DamagedInput, _device
from .jobs_download import job_download
from .jobs_lora import job_lora
from .jobs_sample import job_sample
from .jobs_classifier import job_clf
from .jobs_metrics import job_metrics, job_realfeat


def job_gputest(J, dev):
    import torch
    info = {"device": str(dev)}
    if dev.type == "cuda":
        prop = torch.cuda.get_device_properties(0)
        info.update(name=prop.name, total_gb=round(prop.total_memory / 2**30, 1),
                    bf16=torch.cuda.is_bf16_supported(), cc=f"{prop.major}.{prop.minor}")
        free, total = torch.cuda.mem_get_info()
        info["free_gb"] = round(free / 2**30, 1)
        torch.empty(int(free * 0.5) // 4, dtype=torch.float32, device=dev)   # can half of the free memory be used?
        torch.cuda.empty_cache()
    for dt in ([torch.float32, torch.float16, torch.bfloat16] if dev.type == "cuda" else [torch.float32]):
        a = torch.randn(4096 if dev.type == "cuda" else 256, 4096 if dev.type == "cuda" else 256,
                        device=dev, dtype=dt)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            c = a @ a
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dtm = time.time() - t0
        if not torch.isfinite(c.float()).all():
            raise RuntimeError(f"non-finite matmul result in {dt}")
        n = a.shape[0]
        info[f"tflops_{str(dt).split('.')[-1]}"] = round(20 * 2 * n ** 3 / dtm / 1e12, 2)
    conv = torch.nn.Conv2d(3, 64, 3).to(dev)
    y = conv(torch.randn(8, 3, 224, 224, device=dev))
    if not torch.isfinite(y).all():
        raise RuntimeError("conv test failed")
    log(f"GPU test passed: {info}")
    return info


JOB_FUNCS = {"download": job_download, "lora": job_lora, "sample": job_sample, "clf": job_clf,
             "realfeat": job_realfeat, "metrics": job_metrics, "gputest": job_gputest}


def worker_main(job_file: str) -> int:
    J = read_json(Path(job_file))
    out = Path(J["out"])
    out.mkdir(parents=True, exist_ok=True)
    log(f"worker start: {J['id']} ({J['kind']}) pid {os.getpid()} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    t0 = time.time()
    try:
        dev = None
        if J["kind"] != "download":
            import torch
            dev = _device()
            if dev.type == "cuda":
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                frac = J.get("mem_fraction")
                if frac:
                    torch.cuda.set_per_process_memory_fraction(min(0.98, frac), 0)
            torch.set_num_threads(max(1, min(8, (os.cpu_count() or 8) // 16)))
        res = JOB_FUNCS[J["kind"]](J, dev)
        write_json(out / "DONE.json", {"id": J["id"], "kind": J["kind"], "seconds": round(time.time() - t0, 1),
                                       "result": res, "finished": time.strftime("%c")})
        log(f"worker done: {J['id']} in {fmt_dur(time.time() - t0)}")
        return 0
    except Exception as e:
        tb = traceback.format_exc()
        log(f"worker FAILED: {J['id']}\n{tb}", "ERROR")
        msg = (str(e) + tb).lower()
        if isinstance(e, DamagedInput):
            return 4
        if "out of memory" in msg or "outofmemory" in msg or "cuda error: out of memory" in msg:
            return 3
        return 1
