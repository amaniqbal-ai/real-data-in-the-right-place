"""GPU monitor and environment check."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time

from .config import PIPELINE_VERSION, TINY
from .utils import die, log, warn, write_json
from .context import Ctx


class GPUMonitor(threading.Thread):
    def __init__(self, ctx: Ctx):
        super().__init__(daemon=True)
        self.ctx = ctx
        self.hot = set()
        self.last = {}
        self.stop_flag = False
        self.path = ctx.results / "logs" / "gpu_monitor.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def sample(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,"
                                  "temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=30).stdout
        except Exception:
            return {}
        res = {}
        for line in out.strip().splitlines():
            try:
                i, u, mu, mt, t, pw = [x.strip() for x in line.split(",")]
                res[i] = {"util": float(u), "mem_used": float(mu), "mem_total": float(mt),
                          "temp": float(t), "power": float(pw) if pw not in ("[N/A]", "N/A") else -1.0}
            except Exception:
                continue
        return res

    def run(self):
        new = not self.path.exists()
        while not self.stop_flag:
            s = self.sample()
            if s:
                self.last = s
                try:
                    with open(self.path, "a", encoding="utf-8") as f:
                        if new:
                            f.write("time,gpu,util_pct,mem_used_mb,mem_total_mb,temp_c,power_w\n")
                            new = False
                        ts = time.strftime("%Y-%m-%d %H:%M:%S")
                        for i, v in s.items():
                            f.write(f"{ts},{i},{v['util']},{v['mem_used']},{v['mem_total']},{v['temp']},{v['power']}\n")
                except Exception:
                    pass
                lim = self.ctx.cfg["gpu_temp_pause"]
                hot = {i for i, v in s.items() if v["temp"] >= lim}
                for i in hot - self.hot:
                    warn(f"GPU {i} temperature {s[i]['temp']:.0f}C >= {lim}C: pausing new jobs on it")
                self.hot = hot
            for _ in range(int(self.ctx.cfg["monitor_every_s"])):
                if self.stop_flag:
                    return
                time.sleep(1)


def env_check(ctx: Ctx) -> dict:
    log("=== Phase 0: environment check ===")
    rep = {"time": time.strftime("%c"), "platform": platform.platform(), "python": sys.version,
           "cpu_count": os.cpu_count(), "pipeline_version": PIPELINE_VERSION, "work_dir": str(ctx.work)}
    try:
        import psutil
        rep["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    du = shutil.disk_usage(ctx.work)
    rep["disk_free_gb"] = round(du.free / 2**30, 1)
    log(f"   {rep['platform']}, {rep['cpu_count']} CPU threads, RAM {rep.get('ram_gb', '?')} GB, "
        f"free disk {rep['disk_free_gb']} GB at {ctx.work}")
    if not TINY:
        if du.free < 60 * 2**30:
            die(f"Only {rep['disk_free_gb']} GB free at {ctx.work}. At least 150 GB is needed.")
        if du.free < 150 * 2**30:
            warn("Less than 150 GB free disk. The full run may need ~100-150 GB.")
    gpus = []
    if TINY:
        rep["gpus"] = []
        rep["devices"] = ["0"]
        write_json(ctx.results / "env_report.json", rep)
        return rep
    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60).stdout
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.used,"
                            "temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=60).stdout
    except Exception as e:
        die(f"nvidia-smi failed ({e}). Install the NVIDIA driver.")
    m = re.search(r"CUDA Version:\s*([\d.]+)", smi)
    rep["driver_cuda"] = m.group(1) if m else "?"
    for line in q.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 6:
            gpus.append({"index": parts[0], "name": parts[1], "driver": parts[2], "mem_total_mb": parts[3],
                         "mem_used_mb": parts[4], "temp": parts[5]})
    rep["gpus"] = gpus
    for g in gpus:
        log(f"   GPU {g['index']}: {g['name']}, {int(g['mem_total_mb']) // 1024} GB, driver {g['driver']}, "
            f"{g['mem_used_mb']} MB in use, {g['temp']}C")
    if not gpus:
        die("No NVIDIA GPU found by nvidia-smi.")
    probe = "\n".join([
        "import json, torch",
        "r = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'avail': torch.cuda.is_available(),",
        "     'n': torch.cuda.device_count(), 'names': [], 'caps': [], 'arch': [], 'kernel_ok': False, 'kernel_err': ''}",
        "if r['avail']:",
        "    r['names'] = [torch.cuda.get_device_name(i) for i in range(r['n'])]",
        "    r['caps'] = ['%d.%d' % torch.cuda.get_device_capability(i) for i in range(r['n'])]",
        "    r['arch'] = torch.cuda.get_arch_list()",
        "    try:",
        "        x = torch.ones(64, 64, device='cuda', dtype=torch.float16)",
        "        y = (x @ x).float()",
        "        torch.cuda.synchronize()",
        "        r['kernel_ok'] = bool(torch.isfinite(y).all().item()) and abs(float(y[0, 0].item()) - 64.0) < 0.5",
        "        if not r['kernel_ok']:",
        "            r['kernel_err'] = 'test matmul gave a wrong result: %s' % float(y[0, 0].item())",
        "    except Exception as e:",
        "        r['kernel_err'] = str(e)[:300]",
        "print(json.dumps(r))"])
    try:
        pr = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=300)
        tinfo = json.loads(pr.stdout.strip().splitlines()[-1])
    except Exception as e:
        die(f"PyTorch check failed: {e}\n{getattr(pr, 'stderr', '')[-2000:]}")
    rep["torch"] = tinfo
    log(f"   PyTorch {tinfo['torch']} (CUDA {tinfo['cuda']}), driver supports CUDA {rep['driver_cuda']}, "
        f"torch sees {tinfo['n']} GPU(s)")
    if not tinfo["avail"] or tinfo["n"] == 0:
        die("PyTorch cannot use the GPU. Update the NVIDIA driver (version 570 or newer for RTX 50xx).")
    if not tinfo.get("kernel_ok"):
        die(f"PyTorch {tinfo['torch']} cannot run on this GPU ({tinfo['names']}, compute capability "
            f"{tinfo['caps']}; supported: {tinfo['arch']}). Error: {tinfo.get('kernel_err')}. "
            f"Delete the .venv folder and reinstall PyTorch (see README).")
    try:
        if tuple(map(int, rep["driver_cuda"].split(".")[:2])) < tuple(map(int, str(tinfo["cuda"]).split(".")[:2])):
            die(f"Driver supports CUDA {rep['driver_cuda']} but PyTorch needs {tinfo['cuda']}. Update the driver.")
    except ValueError:
        pass
    log(f"   using {tinfo['n']} GPU(s): {', '.join(tinfo['names'])} (compute capability {', '.join(tinfo['caps'])})")
    small = [g for g in gpus if int(g["mem_total_mb"]) < 20000]
    if small:
        warn(f"GPUs with < 20 GB memory found: {[g['name'] for g in small]}; SDXL models may not fit.")
    busy = [g for g in gpus if int(g["mem_used_mb"]) > 2000]
    if busy:
        warn(f"Some GPUs already use memory (other programs?): {[(g['index'], g['mem_used_mb']) for g in busy]}")
    rep["devices"] = [str(i) for i in range(tinfo["n"])]
    rep["min_vram_gb"] = round(min(int(g["mem_total_mb"]) for g in gpus) / 1024, 1)
    write_json(ctx.results / "env_report.json", rep)
    return rep
