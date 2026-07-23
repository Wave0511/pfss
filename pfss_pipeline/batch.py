"""Sequential dual-rotation publication batch runner and timing report."""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pfss_pipeline.runner import PROJECT_ROOT


def _read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, value: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def _resolve(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _hardware() -> dict:
    result = {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python": sys.version,
        "python_executable": sys.executable,
    }
    try:
        import psutil

        result["physical_cpu_count"] = psutil.cpu_count(logical=False)
        result["memory_bytes"] = int(psutil.virtual_memory().total)
    except ImportError:
        result["physical_cpu_count"] = None
        result["memory_bytes"] = None
    return result


def _append_option(command: list[str], name: str, value) -> None:
    if value is None:
        return
    command.extend([name, str(value)])


def _build_run_command(run: dict, model: dict, output_dir: Path) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "pfss_pipeline.cli",
        "run",
        "--source",
        "all",
        "--cr",
        str(int(run["cr"])),
        "--steps",
        str(run.get("steps", "run")),
        "--out",
        str(output_dir),
        "--nrho",
        str(int(model.get("nrho", 40))),
        "--rss",
        str(float(model.get("rss", 2.5))),
        "--nseeds",
        str(int(model.get("nseeds", 1200))),
        "--seed_mode",
        str(model.get("seed_mode", "balanced")),
        "--max_steps",
        str(int(model.get("max_steps", 6000))),
        "--level1-nlat",
        str(int(model.get("level1_nlat", 360))),
        "--level1-nlon",
        str(int(model.get("level1_nlon", 720))),
        "--level1-vabs",
        str(float(model.get("level1_vabs", 25.0))),
        "--neutral-sigma-cells",
        str(float(model.get("neutral_sigma_cells", 1.0))),
        "--neutral-min-points",
        str(int(model.get("neutral_minimum_points", 4))),
        "--neutral-min-length-deg",
        str(float(model.get("neutral_minimum_length_deg", 1.0))),
    ]
    radii = model.get("neutral_radii_rsun", [1.0, 1.25, 1.5, 2.0, 2.5])
    command.append("--neutral-radii")
    command.extend(str(float(value)) for value in radii)

    _append_option(command, "--hmi-map", _resolve(run.get("hmi_map")))
    _append_option(command, "--gong-map", _resolve(run.get("gong_map")))
    _append_option(command, "--hsos-input", run.get("hsos_input", "synoptic"))
    _append_option(command, "--hsos-map", _resolve(run.get("hsos_map")))
    _append_option(command, "--hsos-full-disk-dir", _resolve(run.get("hsos_full_disk_dir")))
    _append_option(command, "--hsos-hmi-reference", _resolve(run.get("hsos_hmi_reference")))
    _append_option(command, "--hsos-mode", run.get("hsos_mode", "search"))
    _append_option(command, "--hsos-product", run.get("hsos_product", "raw"))
    _append_option(command, "--hsos-kind", run.get("hsos_kind", "c2"))
    if run.get("skip_level1_png", False):
        command.append("--skip-level1-png")
    return command


def _validate_inputs(run: dict) -> dict:
    started = time.perf_counter()
    checked: list[dict] = []
    for key in ("hmi_map", "gong_map", "hsos_map", "hsos_full_disk_dir", "hsos_hmi_reference"):
        path = _resolve(run.get(key))
        if path is None:
            continue
        if not path.exists():
            raise FileNotFoundError(f"Batch input {key} does not exist: {path}")
        checked.append({"name": key, "path": str(path), "is_directory": path.is_dir()})
    return {"seconds": float(time.perf_counter() - started), "inputs": checked}


def _level1_timing(run_root: Path, source: str) -> float | None:
    candidates = sorted((run_root / "outputs" / source / "level1").glob("*_level1_standardized_br_qc.json"))
    if not candidates:
        return None
    return _read_json(candidates[0]).get("processing_seconds")


def _hsos_composition_timing(run_root: Path) -> dict | None:
    path = run_root / "outputs" / "hsos" / "qc" / "hsos_composition_timing.json"
    return _read_json(path) if path.exists() else None


def _command_timing(manifest: dict, source: str, step: str) -> float | None:
    values = [
        float(record["wall_seconds"])
        for record in manifest.get("commands", [])
        if record.get("source") == source and record.get("step") == step and "wall_seconds" in record
    ]
    return float(sum(values)) if values else None


def _collect_run_timing(run_root: Path, validation: dict, child_wall_seconds: float,
                        acquisition_mode: str) -> dict:
    manifest = _read_json(run_root / "manifest.json")
    publication_path = Path(manifest["publication_manifest"])
    publication = _read_json(publication_path)
    stage_by_source = {item["source"].lower(): item for item in publication["stage_timings"]}
    composition = _hsos_composition_timing(run_root)
    rows: list[dict] = []
    for source in ("hmi", "gong", "hsos"):
        stage = stage_by_source[source]
        download_seconds = _command_timing(manifest, source, "download")
        source_pipeline_seconds = _command_timing(manifest, source, "run")
        level1_seconds = _level1_timing(run_root, source)
        row = {
            "carrington_rotation": int(manifest["cr"]),
            "source": source.upper(),
            "acquisition_mode": acquisition_mode,
            "download_seconds": download_seconds,
            "input_validation_seconds": float(validation["seconds"]) / 3.0,
            "source_pipeline_wall_seconds": source_pipeline_seconds,
            "hsos_raw_prepare_seconds": composition.get("raw_prepare_seconds") if source == "hsos" and composition else None,
            "hsos_composition_seconds": composition.get("synoptic_composition_seconds") if source == "hsos" and composition else None,
            "level1_seconds": float(level1_seconds) if level1_seconds is not None else None,
            "pfss_solve_seconds": stage["pfss_solve_seconds"],
            "level2_write_seconds": stage["level2_write_seconds"],
            "field_line_trace_seconds": stage["level3_trace_seconds"],
            "level3_write_and_diagnostics_seconds": stage["level3_write_and_diagnostics_seconds"],
            "level4_single_source_seconds": stage["level4_seconds"],
            "source_processing_total_seconds": (
                float(source_pipeline_seconds or 0.0) + float(stage["source_level2_to_4_seconds"])
            ),
        }
        row["source_network_inclusive_total_seconds"] = (
            row["source_processing_total_seconds"] + float(download_seconds or 0.0)
        )
        rows.append(row)
    return {
        "carrington_rotation": int(manifest["cr"]),
        "run_root": str(run_root),
        "validation": validation,
        "rows": rows,
        "cross_source_level4_seconds": float(publication["cross_source_level4_seconds"]),
        "publication_level2_to_4_seconds": float(publication["runtime_seconds"]),
        "child_end_to_end_wall_seconds": float(child_wall_seconds),
        "manifest": str(run_root / "manifest.json"),
        "publication_manifest": str(publication_path),
    }


def _write_timing_csv(path: Path, run_results: list[dict]) -> None:
    rows = [row for result in run_results for row in result["rows"]]
    names = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def run_batch(config_path: str | Path, output_dir: str | Path | None = None) -> Path:
    config_path = Path(config_path).resolve()
    config = _read_json(config_path)
    root = Path(output_dir).resolve() if output_dir else _resolve(config.get("output_dir"))
    if root is None:
        raise ValueError("Batch config must define output_dir or --out")
    root.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc)
    started = time.perf_counter()
    run_results: list[dict] = []
    model = config.get("model", {})
    acquisition_mode = str(config.get("acquisition_mode", "preexisting_local_archives"))

    for run in config["runs"]:
        cr = int(run["cr"])
        run_root = root / f"cr{cr}"
        validation = _validate_inputs(run)
        command = _build_run_command(run, model, run_root)
        log_path = root / f"CR{cr}_batch.log"
        print(f"[BATCH] CR{cr}: {' '.join(command)}")
        child_started = time.perf_counter()
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            completed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                shell=False,
            )
        child_wall_seconds = time.perf_counter() - child_started
        if completed.returncode != 0:
            raise RuntimeError(f"CR{cr} batch failed with exit code {completed.returncode}; see {log_path}")
        run_results.append(_collect_run_timing(run_root, validation, child_wall_seconds, acquisition_mode))

    timing_csv = root / "dual_rotation_timing.csv"
    timing_json = root / "dual_rotation_timing.json"
    _write_timing_csv(timing_csv, run_results)
    report = {
        "content": "Sequential dual-rotation PFSS publication timing report",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "started_utc": started_utc.isoformat(),
        "config_path": str(config_path),
        "acquisition_mode": acquisition_mode,
        "acquisition_note": (
            "Network download time is populated only when a source download command runs. "
            "Preexisting formal archive files are validated and reported separately."
        ),
        "execution_policy": "Carrington rotations and sources run sequentially to avoid resource contention.",
        "hardware": _hardware(),
        "model": model,
        "runs": run_results,
        "batch_wall_seconds": float(time.perf_counter() - started),
        "timing_csv": timing_csv.name,
    }
    _write_json(timing_json, report)
    print(f"[BATCH DONE] {timing_json}")
    return timing_json
