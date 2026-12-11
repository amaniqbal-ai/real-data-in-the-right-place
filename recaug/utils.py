"""Logging, file and small helper functions."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path


_LOG_FILE = None


def set_log_file(path) -> None:
    global _LOG_FILE
    _LOG_FILE = path
_LOG_LOCK = threading.Lock()


def log(msg: str, level: str = "INFO") -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{level}] {msg}"
    with _LOG_LOCK:
        try:
            print(line, flush=True)
        except Exception:
            print(line.encode("ascii", "replace").decode(), flush=True)
        if _LOG_FILE is not None:
            try:
                with open(_LOG_FILE, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass


def warn(msg: str) -> None:
    log(msg, "WARN")


_LAST_ERROR = [""]


def die(msg: str) -> None:
    _LAST_ERROR[0] = msg
    log(msg, "ERROR")
    log("The pipeline stopped. Fix the problem above, then run the same command again.", "ERROR")
    sys.exit(2)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    for i in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:          # Windows: file briefly locked (antivirus)
            time.sleep(0.5 * (i + 1))
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


def read_json(path: Path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def sha1(s: str, n: int = 10) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]


def seed32(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def rmtree(p: Path) -> None:
    def onerr(func, path, exc):
        try:
            os.chmod(path, 0o777)
            func(path)
        except Exception:
            pass
    if Path(p).exists():
        shutil.rmtree(p, onerror=onerr)


def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}PB"


def fmt_dur(s: float) -> str:
    s = int(max(0, s))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return (f"{d}d " if d else "") + f"{h:02d}h{m:02d}m"


def download(urls, dest: Path, min_bytes: int = 1_000_000, check_zip: bool = True, fail_msg: str = "") -> Path:
    """Download the first working URL to dest (cached, verified, retried)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        if not check_zip or _zip_ok(dest):
            log(f"Using cached download: {dest.name} ({human(dest.stat().st_size)})")
            return dest
        warn(f"Cached file {dest.name} is damaged; downloading again.")
        dest.unlink()
    last = None
    for url in urls:
        for attempt in range(1, 6):
            try:
                log(f"Downloading {url} (attempt {attempt})")
                req = urllib.request.Request(url, headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36", "Accept": "*/*"})
                tmp = dest.with_name(dest.name + ".part")
                with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                    total = int(r.headers.get("Content-Length") or 0)
                    done, t0, last_print = 0, time.time(), 0.0
                    while True:
                        buf = r.read(1 << 20)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        if time.time() - last_print > 15:
                            last_print = time.time()
                            rate = done / max(1e-6, time.time() - t0)
                            tot = f" / {human(total)}" if total else ""
                            log(f"   {human(done)}{tot}  ({human(rate)}/s)")
                if tmp.stat().st_size < min_bytes:
                    raise IOError(f"file too small ({tmp.stat().st_size} bytes)")
                if check_zip and not _zip_ok(tmp):
                    raise IOError("ZIP integrity check failed")
                os.replace(tmp, dest)
                log(f"Downloaded {dest.name}: {human(dest.stat().st_size)}")
                return dest
            except Exception as e:
                last = e
                warn(f"   download failed: {e}")
                time.sleep(min(60, 5 * attempt))
    die(fail_msg or f"Could not download {dest.name}. Last error: {last}. Check the internet connection.")


def _zip_ok(p: Path) -> bool:
    try:
        with zipfile.ZipFile(p) as z:
            return z.testzip() is None
    except Exception:
        return False


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
_ILLEGAL = re.compile(r'[<>:"|?*\x00-\x1f]')


def safe_component(name: str, maxlen: int = 60) -> str:
    name = _ILLEGAL.sub("_", name).strip().rstrip(" .")
    if len(name) > maxlen:
        name = name[:maxlen].rstrip(" .")
    if name.upper().split(".")[0] in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                                      *(f"LPT{i}" for i in range(1, 10))}:
        name = "_" + name
    return name or "_"


def readable_class(name: str) -> str:
    n = name.replace("___", " ").replace("__", " ").replace("_", " ")
    n = re.sub(r"\s+", " ", n).strip().lower()
    if "leaf" not in n:
        n = n + " leaf"
    return n
