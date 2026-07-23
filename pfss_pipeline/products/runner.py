"""Orchestrate independent Level 2-4 publication-product generation."""

from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .common import (
    argv_string,
    load_level1_map,
    load_valid_mask,
    output_record,
    sha256_file,
    software_versions,
    solve_pfss,
    write_json,
)
from .level2 import write_level2_product
from .level3 import write_level3_product
from .level4 import DiagnosticSource, write_cross_source_products, write_level4_product


@dataclass(frozen=True)
class ProductRunConfig:
    output_dir: Path
    nrho: int = 40
    rss: float = 2.5
    nseeds: int = 1200
    seed_mode: str = "balanced"
    random_seed: int = 2026
    max_steps: int | None = 6000
    keep_ambiguous: bool = True
    calibration_block_lat: int = 2
    calibration_block_lon: int = 2
    calibration_clip_g: float = 25.0
    calibration_latitude_limit_deg: float = 60.0
    max_odr_points: int = 100000
    cross_source: bool = True
    neutral_line_radii_rsun: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0, 2.5)
    neutral_line_sigma_cells: float = 1.0
    neutral_line_minimum_points: int = 4
    neutral_line_minimum_length_deg: float = 1.0


def run_publication_products(level1_paths: list[str | Path], config: ProductRunConfig) -> Path:
    if not level1_paths:
        raise ValueError("At least one Level 1 FITS path is required")
    output_root = Path(config.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    diagnostics: list[DiagnosticSource] = []
    output_paths: list[Path] = []
    seen_sources: set[str] = set()
    seen_cr: set[int] = set()
    inputs: list[dict] = []
    stage_timings: list[dict] = []

    for raw_path in level1_paths:
        source_started = time.perf_counter()
        load_started = time.perf_counter()
        level1_path, solar_map, header, source, cr = load_level1_map(raw_path)
        if source in seen_sources:
            raise ValueError(f"Duplicate Level 1 source in one run: {source}")
        seen_sources.add(source)
        seen_cr.add(cr)
        valid_mask = load_valid_mask(level1_path, solar_map.data.shape)
        load_seconds = time.perf_counter() - load_started
        inputs.append(
            {
                "source": source,
                "carrington_rotation": cr,
                "path": str(level1_path),
                "sha256": sha256_file(level1_path),
                "shape": list(solar_map.data.shape),
                "valid_fraction": float(np.mean(valid_mask)),
            }
        )

        source_root = output_root / source.lower()
        print(f"[MODEL] CR{cr} {source}: PFSS solve nrho={config.nrho}, rss={config.rss}")
        solve_started = time.perf_counter()
        pfss_output = solve_pfss(solar_map, config.nrho, config.rss)
        solve_seconds = time.perf_counter() - solve_started
        print(f"[MODEL] CR{cr} {source}: solve completed in {solve_seconds:.2f} s")

        level2 = write_level2_product(
            pfss_output,
            level1_path,
            header,
            source,
            cr,
            source_root / "level2",
            solve_seconds,
        )
        output_paths.extend(level2.paths())
        print(f"[LEVEL2] {level2.hdf5_path}")

        level3 = write_level3_product(
            pfss_output,
            level1_path,
            np.asarray(solar_map.data, dtype=np.float64),
            level2.source_surface_br,
            source,
            cr,
            source_root / "level3",
            nseeds=config.nseeds,
            seed_mode=config.seed_mode,
            random_seed=config.random_seed,
            max_steps=config.max_steps,
            keep_ambiguous=config.keep_ambiguous,
        )
        output_paths.extend(level3.paths())
        print(f"[LEVEL3] {level3.field_lines_vtp}")

        diagnostic = DiagnosticSource(
            source=source,
            cr=cr,
            level1_path=level1_path,
            level1_header=header,
            level1_data=np.asarray(solar_map.data, dtype=np.float64).copy(),
            valid_mask=valid_mask,
            level2=level2,
            level3=level3,
        )
        level4_started = time.perf_counter()
        level4 = write_level4_product(
            diagnostic,
            source_root / "level4",
            neutral_line_radii_rsun=tuple(config.neutral_line_radii_rsun),
            neutral_line_sigma_cells=float(config.neutral_line_sigma_cells),
            neutral_line_minimum_points=int(config.neutral_line_minimum_points),
            neutral_line_minimum_length_deg=float(config.neutral_line_minimum_length_deg),
        )
        level4_seconds = time.perf_counter() - level4_started
        output_paths.extend(level4.paths())
        diagnostics.append(diagnostic)
        print(f"[LEVEL4] {level4.qc_path}")
        stage_timings.append(
            {
                "source": source,
                "carrington_rotation": int(cr),
                "level1_load_seconds": float(load_seconds),
                "pfss_solve_seconds": float(solve_seconds),
                "level2_write_seconds": float(level2.qc["write_seconds"]),
                "level3_trace_seconds": float(level3.qc["trace_seconds"]),
                "level3_write_and_diagnostics_seconds": float(level3.qc["write_and_diagnostics_seconds"]),
                "level3_stage_seconds": float(level3.qc["stage_seconds"]),
                "level4_seconds": float(level4_seconds),
                "source_level2_to_4_seconds": float(time.perf_counter() - source_started),
            }
        )

        # Keep only the arrays needed by cross-source diagnostics.
        del pfss_output, solar_map
        gc.collect()

    if len(seen_cr) != 1 and len(diagnostics) > 1:
        raise ValueError(f"A multi-source publication run must use one Carrington rotation, got {sorted(seen_cr)}")

    cross_product = None
    cross_source_seconds = 0.0
    if config.cross_source:
        cross_started = time.perf_counter()
        cross_product = write_cross_source_products(
            diagnostics,
            output_root / "level4_cross_source",
            block_lat=config.calibration_block_lat,
            block_lon=config.calibration_block_lon,
            clip_g=config.calibration_clip_g,
            latitude_limit_deg=config.calibration_latitude_limit_deg,
            max_odr_points=config.max_odr_points,
            random_seed=config.random_seed,
        )
        if cross_product is not None:
            output_paths.extend(cross_product.paths())
            print(f"[LEVEL4] {cross_product.summary_json}")
        cross_source_seconds = time.perf_counter() - cross_started

    manifest_path = output_root / "manifest_level2_4.json"
    manifest = {
        "content": "PFSS publication Level 2-4 product manifest",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": argv_string(),
        "configuration": asdict(config),
        "software_versions": software_versions(),
        "inputs": inputs,
        "outputs": [output_record(path, output_root) for path in output_paths],
        "stage_timings": stage_timings,
        "cross_source_level4_seconds": float(cross_source_seconds),
        "runtime_seconds": float(time.perf_counter() - started),
        "scientific_conventions": {
            "level2": "PFSSPy native staggered-grid Br/Btheta/Bphi; no interpolation before persistence.",
            "level3": "True traced coordinates without display-only polar stretching; deterministic seeds.",
            "level4": (
                "Common Level 1 cells and masks; area-averaged ODR performs no hidden flip or longitude roll. "
                "PFSS is current-free; source-surface Br=0 is only an HCS-base proxy."
            ),
        },
    }
    write_json(manifest_path, manifest)
    print(f"[DONE] {manifest_path}")
    return manifest_path
