# -*- coding: utf-8 -*-
"""Shared command runner and manifest writer for the unified PFSS pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class CommandRecord:
    source: str
    step: str
    command: list[str]
    log_path: str
    returncode: int
    started_utc: str
    finished_utc: str
    wall_seconds: float


@dataclass
class RunContext:
    cr: int
    out_dir: Path
    steps: set[str]
    project_root: Path = PROJECT_ROOT
    records: list[CommandRecord] = field(default_factory=list)

    @property
    def downloads_dir(self) -> Path:
        return self.out_dir / "downloads"

    @property
    def outputs_dir(self) -> Path:
        return self.out_dir / "outputs"

    @property
    def logs_dir(self) -> Path:
        return self.out_dir / "logs"

    def prepare_dirs(self) -> None:
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def run(self, source: str, step: str, command: list[str], log_name: str) -> None:
        log_path = self.logs_dir / log_name
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{source}:{step}] {' '.join(command)}")
        started_utc = datetime.now(timezone.utc)
        started = time.perf_counter()
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.run(
                command,
                cwd=self.project_root,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                shell=False,
            )
        wall_seconds = time.perf_counter() - started
        finished_utc = datetime.now(timezone.utc)
        self.records.append(
            CommandRecord(
                source=source,
                step=step,
                command=command,
                log_path=str(log_path),
                returncode=int(proc.returncode),
                started_utc=started_utc.isoformat(),
                finished_utc=finished_utc.isoformat(),
                wall_seconds=float(wall_seconds),
            )
        )
        if proc.returncode != 0:
            raise RuntimeError(f"{source}:{step} failed with exit code {proc.returncode}. See {log_path}")

    def write_manifest(self, selected_sources: list[str], extra: dict | None = None) -> Path:
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "project_root": str(self.project_root),
            "cr": int(self.cr),
            "out_dir": str(self.out_dir),
            "sources": selected_sources,
            "steps": sorted(self.steps),
            "python": sys.executable,
            "commands": [record.__dict__ for record in self.records],
        }
        if extra:
            manifest.update(extra)
        path = self.out_dir / "manifest.json"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
        return path


def parse_steps(value: str) -> set[str]:
    raw = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not raw or "all" in raw or "standard" in raw:
        return {"download", "run"}
    if "model" in raw:
        raw.append("run")
    return set(raw)


def python_cmd(script: str | Path, *args: str | os.PathLike[str]) -> list[str]:
    return [sys.executable, str(script), *[str(arg) for arg in args if arg is not None]]
