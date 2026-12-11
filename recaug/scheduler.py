"""Scheduler: runs the job graph on all GPUs with resume and retries."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from .config import IS_WIN, ROOT, SCRIPT, TINY
from .utils import atomic_write_text, die, fmt_dur, log, read_json, warn, write_json
from .context import Ctx
from .jobs_common import _png_ok


def _pid_alive(pid: int, needle: str = "") -> bool:
    try:
        import psutil
        if not psutil.pid_exists(pid):
            return False
        if needle:
            return needle in " ".join(psutil.Process(pid).cmdline())
        return True
    except Exception:
        return False


def _kill_tree(pid: int) -> None:
    try:
        import psutil
        p = psutil.Process(pid)
        for c in p.children(recursive=True):
            c.kill()
        p.kill()
    except Exception:
        pass


class Scheduler:
    KIND_EST = {"download": 600, "gputest": 30, "realfeat": 120, "lora": 1200, "sample": 300,
                "metrics": 60, "clf": 300}

    def __init__(self, ctx: Ctx, devices: list, monitor, uploader, notifier=None):
        self.notifier = notifier
        self.ctx = ctx
        self.devices = devices
        self.monitor = monitor
        self.uploader = uploader
        self.procs = {}

    def is_done(self, j):
        return (Path(j["out"]) / "DONE.json").exists()

    def _repair_samples(self, jobs):
        """Check every finished image-generation job once. Damaged/missing images are deleted and the job is
        re-opened, so it regenerates exactly those images (same seeds) before anything uses them."""
        from concurrent.futures import ThreadPoolExecutor
        todo = [j for j in jobs.values() if j["kind"] == "sample" and self.is_done(j)
                and not (Path(j["out"]) / "VERIFIED.json").exists()]
        if not todo:
            return
        log(f"   checking images of {len(todo)} finished generation jobs (one time)...")
        n_bad_total, reopened = 0, []

        def check(j):
            n = j["params"]["n"]
            d = Path(j["out"]) / "img"
            files = [d / f"c{t}_{i:04d}.png" for t in range(len(j["targets"])) for i in range(n)]
            bad = [f for f in files if not _png_ok(f, delete_bad=True)]
            return j, bad
        with ThreadPoolExecutor(max_workers=16) as ex:
            for j, bad in ex.map(check, todo):
                if bad:
                    n_bad_total += len(bad)
                    reopened.append(j["id"])
                    try:
                        (Path(j["out"]) / "DONE.json").unlink()
                    except Exception:
                        pass
                    warn(f"   {len(bad)} damaged/missing image(s) in {j['id']} (e.g. {bad[0].name}): "
                         f"they will be regenerated")
                else:
                    write_json(Path(j["out"]) / "VERIFIED.json", {"time": time.strftime("%c")})
        if reopened and self.notifier:
            self.notifier.send("Damaged images repaired",
                               f"{n_bad_total} damaged image(s) in {len(reopened)} generation job(s) were deleted and "
                               f"will be regenerated automatically: {', '.join(reopened[:5])}", 3, "wrench")

    def run(self, jobs: dict, title: str):
        cfg = self.ctx.cfg
        spg = cfg["slots_per_gpu"]
        free = {d: spg for d in self.devices}
        cpu_free = cfg["cpu_jobs"]
        self._repair_samples(jobs)
        pending = {i: j for i, j in jobs.items() if not self.is_done(j)}
        done = {i for i in jobs if i not in pending}
        failed, attempts, oom = {}, defaultdict(int), defaultdict(int)
        durations = defaultdict(list)
        total = len(jobs)
        log(f"=== {title}: {total} jobs ({len(done)} already done, {len(pending)} to run) ===")
        # clean up workers left over from an interrupted earlier run
        for j in pending.values():
            pf = Path(j["out"]) / "RUNNING.pid"
            if pf.exists():
                try:
                    pid = int(pf.read_text().strip())
                    if _pid_alive(pid, "--worker"):
                        warn(f"   stopping leftover worker {pid} ({j['id']})")
                        _kill_tree(pid)
                except Exception:
                    pass
                try:
                    pf.unlink()
                except Exception:
                    pass
        t_start, last_status = time.time(), 0.0
        running = {}
        try:
            while pending or running:
                # collect finished
                for jid, (proc, dev, slots, t0) in list(running.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    del running[jid]
                    if dev == "cpu":
                        cpu_free += 1
                    else:
                        free[dev] += slots
                    j = jobs[jid]
                    try:
                        (Path(j["out"]) / "RUNNING.pid").unlink()
                    except Exception:
                        pass
                    if rc == 0 and self.is_done(j):
                        done.add(jid)
                        durations[j["kind"]].append(time.time() - t0)
                    elif rc == 4:
                        # damaged synthetic images: the worker re-opened their generation job(s);
                        # move every re-opened job back to "pending" and retry this job after them
                        dmg = read_json(Path(j["out"]) / "damaged_inputs.json", {}) or {}
                        for sid in dmg:
                            if sid in jobs and sid in done and not self.is_done(jobs[sid]):
                                done.discard(sid)
                                pending[sid] = jobs[sid]
                        pending[jid] = j
                        repairs = getattr(self, "_repairs", 0) + 1
                        self._repairs = repairs
                        warn(f"damaged images found by {jid}: regenerating {list(dmg)} and retrying")
                        if self.notifier and repairs <= 20:
                            self.notifier.send("Damaged images repaired",
                                               f"{sum(len(v) for v in dmg.values())} damaged image(s) in "
                                               f"{', '.join(dmg)} - regenerating automatically and retrying "
                                               f"{jid}. If this repeats often, the disk may have a problem.",
                                               3, "wrench")
                        if repairs > 200:
                            die("Images keep getting damaged on disk (more than 200 repairs). Please check the "
                                "drive (external/USB disk? synced folder? antivirus?) before continuing.")
                    else:
                        attempts[jid] += 1
                        if rc == 3:
                            oom[jid] += 1
                        if attempts[jid] <= cfg["max_retries"]:
                            warn(f"job failed (exit {rc}), retry {attempts[jid]}/{cfg['max_retries']}"
                                 f"{' with smaller batch' if rc == 3 else ''}: {jid}  "
                                 f"(log: {Path(j['out']) / 'log.txt'})")
                            pending[jid] = j
                        else:
                            failed[jid] = rc
                            log(f"job FAILED for good: {jid}  (log: {Path(j['out']) / 'log.txt'})", "ERROR")
                            if self.notifier:
                                self.notifier.failure(f"{title}: {jid} failed 3 times. "
                                                      f"{_log_tail(Path(j['out']) / 'log.txt')}")
                # block jobs whose dependencies failed
                for jid in list(pending):
                    j = pending[jid]
                    if any(d in failed for d in j["deps"]):
                        failed[jid] = "dependency failed"
                        del pending[jid]
                # launch ready jobs
                ready = [j for j in pending.values() if all(d in done for d in j["deps"])]
                ready.sort(key=lambda j: (j["prio"], j["id"]))
                for j in ready:
                    if not j["gpu"]:
                        if cpu_free <= 0:
                            continue
                        dev = "cpu"
                    else:
                        need = min(j["slots"], spg)
                        hot = self.monitor.hot if self.monitor else set()
                        cands = [d for d in self.devices if free[d] >= need and d not in hot]
                        if not cands:
                            continue
                        dev = max(cands, key=lambda d: (free[d], -int(d) if d.isdigit() else 0))
                    proc = self._launch(j, dev, oom[j["id"]])
                    running[j["id"]] = (proc, dev, min(j["slots"], spg), time.time())
                    del pending[j["id"]]
                    if dev == "cpu":
                        cpu_free -= 1
                    else:
                        free[dev] -= min(j["slots"], spg)
                if not running and pending and not ready:
                    missing = {d for j in pending.values() for d in j["deps"] if d not in jobs}
                    die(f"Scheduler stuck: {len(pending)} jobs wait for unknown jobs {list(missing)[:5]}")
                if time.time() - last_status > 120:
                    last_status = time.time()
                    self._status(title, total, done, running, pending, failed, durations, t_start)
                if self.uploader:
                    self.uploader.maybe()
                if self.notifier:
                    self.notifier.progress(self._progress_text(title, total, done, running, pending, failed,
                                                               durations, t_start))
                time.sleep(1.0 if not TINY else 0.2)
        except KeyboardInterrupt:
            warn("Interrupted. Stopping workers... (run the same command again to continue)")
            for jid, (proc, *_r) in running.items():
                _kill_tree(proc.pid)
            raise
        self._status(title, total, done, running, pending, failed, durations, t_start)
        if failed:
            write_json(self.ctx.results / "logs" / f"failed_{title.replace(' ', '_')}.json", failed)
        return done, failed

    def _launch(self, j, dev, oom_level):
        out = Path(j["out"])
        out.mkdir(parents=True, exist_ok=True)
        spec = dict(j)
        spec["cfg"] = self.ctx.cfg
        spec["oom_level"] = oom_level
        if dev != "cpu":
            spec["mem_fraction"] = min(1.0, j["slots"] / self.ctx.cfg["slots_per_gpu"]) * 0.96
        write_json(out / "job.json", spec)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = dev if dev != "cpu" else "-1"
        env.update(_worker_env(self.ctx))
        logf = open(out / "log.txt", "a", encoding="utf-8")
        logf.write(f"\n===== launch {time.strftime('%c')} on device {dev} (oom_level {oom_level}) =====\n")
        logf.flush()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if IS_WIN else 0
        proc = subprocess.Popen([sys.executable, str(SCRIPT), "--worker", str(out / "job.json")],
                                stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT),
                                creationflags=flags)
        logf.close()
        atomic_write_text(out / "RUNNING.pid", str(proc.pid))
        return proc

    def _eta(self, pending, durations):
        est = 0.0
        for j in list(pending.values()):
            d = durations.get(j["kind"])
            est += (sum(d) / len(d)) if d else self.KIND_EST.get(j["kind"], 300)
        return est / max(1, len(self.devices) * self.ctx.cfg["slots_per_gpu"])

    def _progress_text(self, title, total, done, running, pending, failed, durations, t_start):
        gpu = ""
        if self.monitor and self.monitor.last:
            gpu = "\nGPU: " + ", ".join(f"#{i} {v['util']:.0f}% {v['temp']:.0f}C "
                                       f"{v['mem_used'] / 1024:.0f}/{v['mem_total'] / 1024:.0f}GB"
                                       for i, v in sorted(self.monitor.last.items()))
        return (f"{title}: {len(done)}/{total} jobs done ({100 * len(done) / max(1, total):.0f}%), "
                f"{len(failed)} failed, running {len(running)}.\nElapsed {fmt_dur(time.time() - t_start)}, "
                f"time left about {fmt_dur(self._eta(pending, durations))}.{gpu}")

    def _status(self, title, total, done, running, pending, failed, durations, t_start):
        rem = defaultdict(int)
        for j in list(pending.values()):
            rem[j["kind"]] += 1
        est = 0.0
        for k, n in rem.items():
            d = durations.get(k)
            est += n * (sum(d) / len(d) if d else self.KIND_EST.get(k, 300))
        cap = max(1, len(self.devices) * self.ctx.cfg["slots_per_gpu"])
        eta = est / cap
        gpu = ""
        if self.monitor and self.monitor.last:
            gpu = " | GPU util " + " ".join(f"{i}:{v['util']:.0f}%/{v['temp']:.0f}C"
                                             for i, v in sorted(self.monitor.last.items()))
        log(f"[{title}] done {len(done)}/{total}, running {len(running)}, waiting {len(pending)}, "
            f"failed {len(failed)}, elapsed {fmt_dur(time.time() - t_start)}, "
            f"rough ETA {fmt_dur(eta)}{gpu}")
        write_json(self.ctx.results / "progress.json",
                   {"phase": title, "done": len(done), "total": total, "running": sorted(running),
                    "failed": failed, "eta_hours": round(eta / 3600, 1), "time": time.strftime("%c")})


def _log_tail(path: Path, n: int = 6) -> str:
    try:
        lines = [l for l in Path(path).read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        return "Last lines: " + " | ".join(l.strip()[:160] for l in lines[-n:])
    except Exception:
        return ""


def _worker_env(ctx: Ctx) -> dict:
    env = {"HF_HOME": str(ctx.hf_home()), "TORCH_HOME": str(ctx.hf_home() / "torch"),
           "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "TOKENIZERS_PARALLELISM": "false", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
           "DIFFUSERS_VERBOSITY": "error", "TRANSFORMERS_VERBOSITY": "error",
           "HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTHONWARNINGS": "ignore"}
    if TINY:
        env["PDC_TINY"] = "1"
    return env
