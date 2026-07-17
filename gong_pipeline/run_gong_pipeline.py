# -*- coding: utf-8 -*-
"""
GONG one-command VTK pipeline.

GONG mrzqs FITS files downloaded under gong/zqs are already synoptic CEA maps,
so this pipeline intentionally does NOT run the optional HMI-GONG calibration
script.

Input options:
  1. Use an explicit GONG FITS file with --map
  2. Use --cr and --gong_root to select a downloaded file from gong/zqs
  3. Add --download to download missing GONG files for that CR first

Example:
python gong_pipeline\\run_gong_pipeline.py --cr 2200 --gong_root gong --work_dir gong_pipeline\\runs\\cr2200
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VTK_MERGED_PATH = PROJECT_ROOT / "hsoc_pfss_to_vtk_merged.py"
GONG_DOWNLOADER_PATH = Path(__file__).resolve().parent / "data_download_gong_new.py"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pfss_pipeline.level1 import add_level1_arguments, build_level1_product


def _load_module(module_name: str, path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required script not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gong_timestamp_key(path: Path):
    match = re.search(r"mrzqs(\d{6})t(\d{4})", path.name)
    if not match:
        return path.name
    return match.group(1), match.group(2), path.name


def find_gong_fits(gong_root: str | Path, cr: int | None = None, select: str = "middle") -> Path:
    root = Path(gong_root)
    if not root.exists():
        raise FileNotFoundError(f"GONG root directory not found: {root}")

    candidates = sorted(root.rglob("*.fits"), key=_gong_timestamp_key)
    if cr is not None:
        tag = f"c{int(cr)}"
        candidates = [p for p in candidates if tag in p.name.lower()]

    if not candidates:
        detail = f" for CR {cr}" if cr is not None else ""
        raise FileNotFoundError(f"No downloaded GONG FITS files found under {root}{detail}.")

    if select == "first":
        return candidates[0]
    if select == "last":
        return candidates[-1]
    if select == "middle":
        return candidates[len(candidates) // 2]
    raise ValueError(f"Unknown --select value: {select}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run GONG synoptic FITS -> sphere VTK + PFSS field-line VTK."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--map", type=str, help="Explicit downloaded GONG mrzqs FITS file.")
    source.add_argument("--cr", type=int, help="Carrington rotation number, used to find/download GONG FITS files.")

    parser.add_argument("--gong_root", default="gong", help="Downloaded GONG root folder, usually ./gong.")
    parser.add_argument("--download", action="store_true", help="Download GONG files for --cr before selecting a file.")
    parser.add_argument("--workers", type=int, default=8, help="Downloader worker count when --download is used.")
    parser.add_argument(
        "--select",
        choices=["first", "middle", "last"],
        default="middle",
        help="Which downloaded GONG FITS to use when --cr is provided.",
    )
    parser.add_argument(
        "--work_dir",
        default="gong_pipeline/runs/gong_run",
        help="Pipeline output directory. Subfolders fits/ and vtk/ will be created under it.",
    )
    parser.add_argument(
        "--no_copy_input",
        action="store_true",
        help="Use the selected GONG FITS in place instead of copying it into <work_dir>/fits.",
    )
    add_level1_arguments(parser)
    parser.add_argument(
        "--level1_no_gong_lon_flip",
        action="store_true",
        help="Disable the GONG value-axis flip used to match the Carrington WCS orientation.",
    )

    parser.add_argument("--skip_sphere", action="store_true", help="Do not generate the photospheric sphere VTK.")
    parser.add_argument("--sphere_radius", type=float, default=1.0, help="Sphere radius in Rsun.")
    parser.add_argument("--no_balance_flux", action="store_true", help="Disable net-flux balance correction for sphere VTK.")
    parser.add_argument("--no_smooth_zero_band", action="store_true", help="Disable near-zero longitude band smoothing.")
    parser.add_argument("--zero_band_thresh", type=float, default=0.5, help="Near-zero longitude band threshold in Gauss.")
    parser.add_argument("--zero_band_min_frac", type=float, default=0.95, help="Minimum fraction for zero-band detection.")

    parser.add_argument("--skip_field_lines", action="store_true", help="Do not generate PFSS field-line VTK.")
    parser.add_argument("--nrho", type=int, default=40, help="PFSS radial grid points.")
    parser.add_argument("--rss", type=float, default=2.5, help="Source surface radius in Rsun.")
    parser.add_argument("--nseeds", type=int, default=1200, help="Number of field-line seeds.")
    parser.add_argument("--seed_mode", choices=["grid", "random", "balanced"], default="balanced")
    parser.add_argument("--max_steps", type=int, default=6000, help="Field-line tracing max steps.")
    parser.add_argument("--keep_ambiguous", action="store_true", help="Keep incomplete traced lines, colored gray.")
    parser.add_argument("--polar_stretch_max", type=float, default=0.0, help="Max extra stretch near poles; 0 disables.")
    parser.add_argument("--polar_stretch_lat0", type=float, default=45.0, help="Latitude threshold for stretch weighting.")
    parser.add_argument("--polar_stretch_power", type=float, default=1.5, help="Latitude decay power for stretch weighting.")
    return parser


def choose_input_map(args) -> Path:
    if args.map:
        path = Path(args.map)
        if not path.exists():
            raise FileNotFoundError(f"GONG FITS file not found: {path}")
        return path

    if args.download:
        downloader = _load_module("gong_downloader_pipeline_source", GONG_DOWNLOADER_PATH)
        downloader.main_for_cr(int(args.cr), str(args.gong_root), int(args.workers))

    return find_gong_fits(args.gong_root, cr=int(args.cr), select=args.select)


def run_pipeline(args) -> list[str]:
    vtk = _load_module("gong_vtk_pipeline_source", VTK_MERGED_PATH)

    work_dir = Path(args.work_dir)
    fits_dir = work_dir / "fits"
    vtk_dir = work_dir / "vtk"
    fits_dir.mkdir(parents=True, exist_ok=True)
    vtk_dir.mkdir(parents=True, exist_ok=True)

    selected_map = choose_input_map(args)
    if args.no_copy_input:
        input_map = selected_map
    else:
        input_map = fits_dir / selected_map.name
        if selected_map.resolve() != input_map.resolve():
            shutil.copy2(selected_map, input_map)

    outputs = [str(input_map)]
    print("=" * 80)
    print("[GONG] selected synoptic FITS")
    print("=" * 80)
    print(input_map)
    print("Note: HMI-GONG calibration is not part of this pipeline.")

    level1 = build_level1_product(
        input_fits=input_map,
        output_dir=work_dir / "level1",
        source_name="GONG",
        cr=args.cr,
        output_shape=(int(args.level1_nlat), int(args.level1_nlon)),
        write_png=not args.skip_level1_png,
        vabs=float(args.level1_vabs),
        flip_longitude=not args.level1_no_gong_lon_flip,
    )
    outputs.extend(level1.output_paths())

    print("=" * 80)
    print("[VTK] Synoptic FITS -> VTK outputs")
    print("=" * 80)

    if not args.skip_sphere:
        outputs.append(
            vtk.run_sphere_vtk(
                str(input_map),
                str(vtk_dir),
                sphere_radius=float(args.sphere_radius),
                balance_flux=not args.no_balance_flux,
                smooth_zero_band=not args.no_smooth_zero_band,
                zero_band_thresh=float(args.zero_band_thresh),
                zero_band_min_frac=float(args.zero_band_min_frac),
            )
        )

    if not args.skip_field_lines:
        outputs.append(
            vtk.run_field_lines_vtk(
                str(input_map),
                str(vtk_dir),
                int(args.nrho),
                float(args.rss),
                int(args.nseeds),
                args.seed_mode,
                args.max_steps,
                bool(args.keep_ambiguous),
                float(args.polar_stretch_max),
                float(args.polar_stretch_lat0),
                float(args.polar_stretch_power),
            )
        )

    print("=" * 80)
    print("[DONE] GONG pipeline outputs")
    print("=" * 80)
    for path in outputs:
        print(path)
    return outputs


def main() -> None:
    args = build_parser().parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
