"""Optional phone notifications (ntfy or Telegram)."""
from __future__ import annotations

import json
import platform
import threading
import time
import urllib.request
from pathlib import Path

from .config import ROOT
from .utils import log, sha1, warn


class Notifier:
    """Phone notifications via ntfy (no account needed) and/or Telegram. Never raises."""

    def __init__(self, cfg: dict):
        import queue
        self.cfg = cfg.get("notify", {})
        conf = {}
        f = ROOT / "notify.txt"
        if f.exists():
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    conf[k.strip().lower()] = v.strip()
        self.topic = conf.get("ntfy_topic", "")
        if "change" in self.topic.lower() or " " in self.topic:
            self.topic = ""
        self.server = conf.get("ntfy_server", self.cfg.get("ntfy_server", "https://ntfy.sh")).rstrip("/")
        self.tg_token = conf.get("telegram_token", "")
        self.tg_chat = conf.get("telegram_chat_id", "")
        self.enabled = bool(self.topic or (self.tg_token and self.tg_chat))
        self.host = platform.node() or "PC"
        self.q = queue.Queue()
        self.last_progress = 0.0
        self.n_fail_msgs = 0
        if self.enabled:
            threading.Thread(target=self._loop, daemon=True).start()
            log(f"   notifications ON ({'ntfy topic ' + self.topic if self.topic else ''}"
                f"{' + ' if self.topic and self.tg_token else ''}{'Telegram' if self.tg_token else ''})")
        else:
            warn("Phone notifications are OFF (no notify.txt with ntfy_topic=... in the repository folder).")

    def send(self, title: str, text: str, priority: int = 3, tags: str = "", file=None):
        if self.enabled:
            self.q.put((title, text, priority, tags, file))

    def progress(self, text: str):
        every = float(self.cfg.get("progress_every_min", 60)) * 60
        if time.time() - self.last_progress >= every:
            self.last_progress = time.time()
            self.send("Progress", text, 2, "hourglass_flowing_sand")

    def failure(self, text: str):
        self.n_fail_msgs += 1
        if self.n_fail_msgs <= int(self.cfg.get("max_failure_msgs", 15)):
            self.send("Job failed", text, 4, "warning")

    def flush(self, timeout: float = 60):
        try:
            t0 = time.time()
            while self.enabled and not self.q.empty() and time.time() - t0 < timeout:
                time.sleep(0.5)
            time.sleep(1.0 if self.enabled else 0)
        except KeyboardInterrupt:
            pass

    def _loop(self):
        while True:
            item = self.q.get()
            for attempt in range(4):
                try:
                    self._deliver(*item)
                    break
                except Exception as e:
                    if attempt == 3:
                        warn(f"notification not delivered: {e}")
                    time.sleep(5 * (attempt + 1))

    def _deliver(self, title, text, priority, tags, file):
        title = f"[{self.host}] {title}"
        if self.topic:
            hdr = {"Title": title.encode("ascii", "replace").decode(), "Priority": str(priority)}
            if tags:
                hdr["Tags"] = tags
            url = f"{self.server}/{self.topic}"
            if file and Path(file).exists() and Path(file).stat().st_size < 14_000_000:
                hdr["Filename"] = Path(file).name
                hdr["Message"] = text[:900].encode("ascii", "replace").decode().replace("\n", " | ")
                req = urllib.request.Request(url, data=Path(file).read_bytes(), headers=hdr, method="PUT")
            else:
                req = urllib.request.Request(url, data=text[:3900].encode("utf-8"), headers=hdr, method="POST")
            urllib.request.urlopen(req, timeout=30).read()
        if self.tg_token and self.tg_chat:
            base = f"https://api.telegram.org/bot{self.tg_token}"
            body = json.dumps({"chat_id": self.tg_chat, "text": f"{title}\n{text}"[:4000]}).encode()
            urllib.request.urlopen(urllib.request.Request(f"{base}/sendMessage", data=body,
                                   headers={"Content-Type": "application/json"}), timeout=30).read()
            if file and Path(file).exists() and Path(file).stat().st_size < 45_000_000:
                bnd = "----pdc" + sha1(str(time.time()), 16)
                parts = (f"--{bnd}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{self.tg_chat}\r\n"
                         f"--{bnd}\r\nContent-Disposition: form-data; name=\"document\"; "
                         f"filename=\"{Path(file).name}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode()
                data = parts + Path(file).read_bytes() + f"\r\n--{bnd}--\r\n".encode()
                urllib.request.urlopen(urllib.request.Request(
                    f"{base}/sendDocument", data=data,
                    headers={"Content-Type": f"multipart/form-data; boundary={bnd}"}), timeout=120).read()
