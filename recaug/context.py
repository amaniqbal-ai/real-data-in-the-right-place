"""Run context: paths of the work folder and finished-step markers."""
from __future__ import annotations

import time
from pathlib import Path

from .utils import write_json


class Ctx:
    def __init__(self, cfg: dict, work: Path, label: str):
        self.cfg = cfg
        self.work = Path(work)
        self.label = label                       # "main" or "smoke"
        self.data = self.data_root()             # shared between smoke and main
        self.jobs = self.work / "jobs"
        self.state = self.work / "state"
        self.results = self.work / "results"
        for d in (self.jobs, self.state, self.results):
            d.mkdir(parents=True, exist_ok=True)

    def data_root(self) -> Path:
        base = self.work if self.label == "main" else self.work.parent
        return base / "data"

    def done(self, key: str) -> bool:
        return (self.state / f"{key}.ok").exists()

    def mark(self, key: str, info=None) -> None:
        write_json(self.state / f"{key}.ok", {"time": time.strftime("%c"), "info": info})

    def hf_home(self) -> Path:
        return (self.work if self.label == "main" else self.work.parent) / "hf_cache"

    def models_dir(self) -> Path:
        return (self.work if self.label == "main" else self.work.parent) / "models"
