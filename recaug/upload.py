"""File downloads and optional Google Drive upload with rclone."""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

from .config import IS_WIN, ROOT
from .utils import log, warn
from .context import Ctx


_BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
               "Chrome/124.0 Safari/537.36")
_RCLONE_CACHE: dict = {}          # once per run: {"exe": path or None, "why": reason}


def _fetch_file(url: str, dest: Path, timeout: int = 180) -> bool:
    """Download one file with a browser User-Agent. Never raises."""
    try:
        tmp = dest.with_name(dest.name + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": _BROWSER_UA, "Accept": "*/*"})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, dest)
        return dest.stat().st_size > 100_000
    except Exception as e:
        warn(f"   rclone download from {url} failed: {e}")
        return False


def _curl_file(url: str, dest: Path) -> bool:
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        return False
    try:
        r = subprocess.run([curl, "-L", "--fail", "--retry", "3", "-A", _BROWSER_UA, "-o", str(dest), url],
                           capture_output=True, text=True, timeout=600)
        return r.returncode == 0 and dest.exists() and dest.stat().st_size > 100_000
    except Exception as e:
        warn(f"   curl download failed: {e}")
        return False


def find_rclone(ctx: Ctx):
    """Find or download rclone ONCE per run. Returns path or None. Never raises."""
    if "exe" in _RCLONE_CACHE:
        return _RCLONE_CACHE["exe"]
    name = "rclone.exe" if IS_WIN else "rclone"
    exe = None
    for cand in (ROOT / name, ROOT / "tools" / "rclone" / name):          # manually placed copy first
        if cand.exists():
            exe = str(cand)
            break
    if not exe:
        exe = shutil.which("rclone")
    if not exe and IS_WIN:
        urls = [ctx.cfg["rclone_url"],
                "https://downloads.rclone.org/v1.68.2/rclone-v1.68.2-windows-amd64.zip"]
        z = ROOT / "tools" / "rclone_download.zip"
        z.parent.mkdir(parents=True, exist_ok=True)
        for url in urls:
            ok = _fetch_file(url, z) or _curl_file(url, z)
            if not ok:
                continue
            try:
                with zipfile.ZipFile(z) as zf:
                    member = next(n for n in zf.namelist() if n.lower().endswith("rclone.exe"))
                    out = ROOT / "tools" / "rclone" / "rclone.exe"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, open(out, "wb") as f:
                        shutil.copyfileobj(src, f)
                exe = str(out)
                log(f"   rclone downloaded: {exe}")
                break
            except Exception as e:
                warn(f"   rclone ZIP from {url} is not usable: {e}")
        try:
            z.unlink()
        except Exception:
            pass
        if not exe:
            warn("   Could not download rclone. Uploads are OFF for this run (the experiment continues). "
                 "Fix: download rclone-v1.68.2-windows-amd64.zip in a browser and put rclone.exe in the repository folder.")
    _RCLONE_CACHE["exe"] = exe
    return exe


def _rclone_problem(text: str) -> str:
    """Plain-English explanation of an rclone error, or '' if it is harmless."""
    t = text.lower()
    if "directory not found" in t and "error" not in t.replace("directory not found", ""):
        return ""
    if "401" in t or "invalid credentials" in t or "invalid_grant" in t or "token expired" in t \
            or "unauthorized" in t:
        return ("Google Drive login is no longer valid (401 / invalid credentials). On a PC with a browser run "
                "'rclone config reconnect gdrive:' and send the new rclone.conf; replace the old file in the "
                "repository folder. The experiment continues meanwhile.")
    if "403" in t and ("quota" in t or "ratelimit" in t or "rate limit" in t):
        return "Google Drive rate limit / quota reached; uploads will be retried later."
    if "storagequotaexceeded" in t.replace(" ", "") or "storage quota" in t:
        return "Google Drive is full. Free some space in Drive."
    return ""


def rclone_setup(ctx: Ctx):
    """Returns (rclone_exe, conf_path) or (None, reason). Never raises."""
    up = ctx.cfg["upload"]
    if not up.get("enabled"):
        return None, "upload disabled in CONFIG"
    conf = ROOT / "rclone.conf"
    if not conf.exists():
        return None, f"rclone.conf not found in the repository folder ({conf})"
    if "rclone_check" in _RCLONE_CACHE:
        return _RCLONE_CACHE["rclone_check"]
    exe = find_rclone(ctx)
    if not exe:
        res = (None, "rclone is not available")
    else:
        try:
            t = subprocess.run([exe, "--config", str(conf), "lsd", f"{up['remote']}:"],
                               capture_output=True, text=True, timeout=120)
            err = (t.stderr or "")
            if "being retired" in err:
                warn("   rclone uses its shared Google client ID, which Google is retiring. Uploads still work "
                     "for now; a private client ID avoids this (see README).")
            if t.returncode != 0:
                why = _rclone_problem(err) or f"rclone cannot reach '{up['remote']}:' -> {err.strip()[-300:]}"
                res = (None, why)
            else:
                res = (exe, str(conf))
        except Exception as e:
            res = (None, f"rclone test failed: {e}")
    _RCLONE_CACHE["rclone_check"] = res
    return res


class Uploader:
    """Background uploads of the results folder. A failed upload is only logged; it never stops the run."""

    def __init__(self, ctx: Ctx, suffix="", notifier=None):
        self.ctx = ctx
        self.suffix = suffix
        self.notifier = notifier
        self.thread = None
        self.last = 0.0
        self.warned = set()
        self.exe, self.conf = None, ""
        try:
            self.exe, self.conf = rclone_setup(ctx)
        except Exception as e:
            self.exe, self.conf = None, f"rclone setup error: {e}"
        if self.exe:
            log(f"   results will be uploaded to {ctx.cfg['upload']['remote']}:"
                f"{ctx.cfg['upload']['folder']}/{ctx.cfg['run_name']}{suffix}")
        else:
            warn(f"Google Drive upload is OFF: {self.conf}. Results stay in {ctx.results}")
            self._tell("Drive upload is OFF", f"{self.conf}\nThe experiment continues; results stay on the PC.")

    def _tell(self, title, text):
        if self.notifier and title not in self.warned:
            self.warned.add(title)
            self.notifier.send(title, text, 4, "warning")

    def _copy(self):
        try:
            up = self.ctx.cfg["upload"]
            dest = f"{up['remote']}:{up['folder']}/{self.ctx.cfg['run_name']}{self.suffix}"
            cmd = [self.exe, "--config", self.conf, "copy", str(self.ctx.results), dest,
                   "--exclude", "rclone.conf", "--exclude", "*.tmp*",
                   "--transfers", "8", "--checkers", "16", "--retries", "5", "--low-level-retries", "20"]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3 * 3600)
            if r.returncode == 0:
                log(f"   upload ok -> {dest}")
            else:
                why = _rclone_problem(r.stderr or "")
                warn(f"   upload failed (the experiment continues): {why or (r.stderr or '').strip()[-400:]}")
                if why:
                    self._tell("Drive upload problem", why)
        except Exception as e:
            warn(f"   upload error (the experiment continues): {e}")

    def push(self, wait=False):
        if not self.exe:
            return
        try:
            if self.thread and self.thread.is_alive():
                if not wait:
                    return
                self.thread.join(timeout=3 * 3600)
            self.last = time.time()
            self.thread = threading.Thread(target=self._copy, daemon=True)
            self.thread.start()
            if wait:
                self.thread.join(timeout=3 * 3600)
        except Exception as e:
            warn(f"   upload could not start: {e}")

    def maybe(self):
        if self.exe and time.time() - self.last > self.ctx.cfg["upload"].get("every_minutes", 10) * 60:
            self.push()
