# -*- coding: utf-8 -*-
"""
Run the HSOS raw full-disk workflow.

Pipeline:

    HSOS raw full-disk FITS directory
      -> HSOS Carrington synoptic FITS products
      -> optional PFSS sphere/field-line VTK products

This entry point wraps the older HSOS composition/calibration script so the
published pipeline can run without GUI file selection.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HSOS_COMPOSER_PATH = Path(__file__).resolve().parent / "final hsos_hmi_titles_english_only_uniform_panels.py"
VTK_MERGED_PATH = PROJECT_ROOT / "hsoc_pfss_to_vtk_merged.py"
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
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def find_hsos_raw_files(input_dir: str | Path, file_glob: str = "") -> list[Path]:
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"HSOS raw input directory not found: {root}")

    patterns = [file_glob] if file_glob else ["*.fits", "*.fit", "*.fts"]
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(root.rglob(pattern))

    paths = sorted(set(paths))
    if not paths:
        raise FileNotFoundError(f"No HSOS raw FITS files found under {root} with glob {file_glob!r}.")
    return paths


def read_first_2d_image(path: str | Path):
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            data = hdu.data
            if data is None:
                continue
            arr = np.squeeze(np.asarray(data, dtype=np.float32))
            if arr.ndim == 2:
                return arr, hdu.header.copy()
    raise ValueError(f"No 2D image HDU found in {path}")


def extract_al5_magnetogram(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the AL5 continuum and longitudinal-field proxy as 2D arrays."""
    arr = np.asarray(data)
    if arr.ndim != 3:
        raise ValueError(f"Expected a three-dimensional AL5 cube, got {arr.shape}")
    if arr.shape[0] == 2:
        frame0, frame1 = arr[0], arr[1]
    elif arr.shape[-1] == 2:
        frame0, frame1 = arr[..., 0], arr[..., 1]
    else:
        raise ValueError(f"Cannot identify the two AL5 polarization frames in {arr.shape}")

    frame0 = frame0.astype(np.float32)
    frame1 = frame1.astype(np.float32)
    continuum = 0.5 * (frame0 + frame1)
    magnetogram = 0.5 * (frame0 - frame1)
    return continuum, magnetogram


def estimate_disk_mask(continuum: np.ndarray) -> np.ndarray:
    """Estimate the solar disk from AL5 continuum intensity."""
    image = np.asarray(continuum, dtype=np.float32)
    ny, nx = image.shape
    border_width = max(4, min(ny, nx) // 50)
    border = np.concatenate(
        [
            image[:border_width].ravel(),
            image[-border_width:].ravel(),
            image[:, :border_width].ravel(),
            image[:, -border_width:].ravel(),
        ]
    )
    finite_border = border[np.isfinite(border)]
    finite_image = image[np.isfinite(image)]
    if finite_border.size == 0 or finite_image.size == 0:
        raise ValueError("Cannot estimate the AL5 disk from an empty continuum image")

    background = float(np.median(finite_border))
    bright = float(np.percentile(finite_image, 95.0))
    threshold = background + 0.05 * (bright - background)
    candidate = np.isfinite(image) & (image > threshold)

    row_ids = np.flatnonzero(candidate.sum(axis=1) > max(8, int(0.10 * nx)))
    col_ids = np.flatnonzero(candidate.sum(axis=0) > max(8, int(0.10 * ny)))
    if row_ids.size == 0 or col_ids.size == 0:
        raise ValueError("Cannot locate the AL5 solar disk from continuum intensity")

    cy = 0.5 * (float(row_ids[0]) + float(row_ids[-1]))
    cx = 0.5 * (float(col_ids[0]) + float(col_ids[-1]))
    radius = 0.25 * (
        float(row_ids[-1] - row_ids[0] + 1) + float(col_ids[-1] - col_ids[0] + 1)
    )
    yy, xx = np.ogrid[:ny, :nx]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.995 * radius) ** 2


def prepare_hsos_raw_files(raw_paths: list[Path], out_dir: Path) -> list[Path]:
    """Convert two-frame AL5 cubes to masked 2D magnetograms for the composer."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[Path] = []
    converted = 0
    for path in raw_paths:
        with fits.open(path, memmap=False, ignore_missing_end=True) as hdul:
            hdu = next((item for item in hdul if item.data is not None), None)
            if hdu is None:
                raise ValueError(f"No image data found in HSOS file: {path}")
            data = np.asarray(hdu.data)
            header = hdu.header.copy()

        if data.ndim == 2:
            prepared.append(path)
            continue

        continuum, magnetogram = extract_al5_magnetogram(data)
        disk_mask = estimate_disk_mask(continuum)
        magnetogram = magnetogram.astype(np.float32)
        magnetogram[~disk_mask] = np.nan

        output = out_dir / f"{path.stem}_mag.fits"
        header["CONTENT"] = "HSOS AL5 longitudinal magnetogram proxy"
        header.add_history("Converted AL5 frames using B_proxy=(frame0-frame1)/2.")
        header.add_history("Solar disk estimated from (frame0+frame1)/2; off-disk pixels set to NaN.")
        fits.PrimaryHDU(data=magnetogram, header=header).writeto(output, overwrite=True)
        prepared.append(output)
        converted += 1

    if converted:
        print(f"[HSOS AL5] prepared two-frame files: {converted}")
    return prepared


def prepare_hmi_for_legacy_reader(hmi_path: str | Path, out_dir: Path) -> Path:
    """Write a two-HDU HMI file because the legacy HSOS composer reads ext=1."""
    hmi_path = Path(hmi_path)
    if not hmi_path.exists():
        raise FileNotFoundError(f"HMI reference FITS not found: {hmi_path}")

    data, header = read_first_2d_image(hmi_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared = out_dir / hmi_path.name

    primary = fits.PrimaryHDU()
    image = fits.ImageHDU(data=data.astype(np.float32), header=header, name="HMI")
    fits.HDUList([primary, image]).writeto(prepared, overwrite=True)
    return prepared


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run HSOS raw full-disk FITS -> synoptic FITS -> optional PFSS/VTK."
    )
    parser.add_argument("--input_dir", required=True, help="Directory containing raw HSOS full-disk FITS files.")
    parser.add_argument("--hmi", required=True, help="HMI synoptic FITS reference used by the legacy HSOS composer.")
    parser.add_argument("--cr", type=int, default=None, help="Carrington rotation stored in the Level 1 product metadata.")
    parser.add_argument(
        "--work_dir",
        default="hsos_pipeline/runs/hsos_full_disk_run",
        help="Pipeline output directory. Subfolders fits/, vtk/, and support/ are created under it.",
    )
    parser.add_argument(
        "--file_glob",
        default="",
        help="Optional raw HSOS filename glob. By default, *.fits, *.fit, and *.fts are all included.",
    )
    parser.add_argument("--topk", type=int, default=10, help="Top geometry candidates retained during legacy search.")
    parser.add_argument(
        "--mode",
        choices=["search", "fixed"],
        default="search",
        help="search reproduces the legacy parameter search; fixed composes once with provided parameters.",
    )
    parser.add_argument("--target_corr", type=float, default=0.80, help="Legacy target correlation for smoothing search.")
    parser.add_argument("--target_a", type=float, default=0.82, help="Legacy display gain target used by save_results.")
    parser.add_argument(
        "--product",
        choices=["raw", "smoothed", "calibrated"],
        default="raw",
        help=(
            "Which composed HSOS FITS product should be sent to Level 1 and PFSS/VTK. "
            "The default raw product preserves the composed map without spatial smoothing; "
            "smoothed and calibrated are explicit diagnostic alternatives."
        ),
    )
    parser.add_argument("--op", default="none", choices=["none", "rot180", "fliplr", "flipud"], help="Fixed-mode raw operation.")
    parser.add_argument("--lon_mode", default="plus", choices=["plus", "minus"], help="Fixed-mode Carrington longitude rule.")
    parser.add_argument("--post_op", default="none", choices=["none", "rot180", "fliplr", "flipud"], help="Fixed-mode post operation.")
    parser.add_argument("--use_B0", action="store_true", help="Fixed-mode solar B0 correction.")
    parser.add_argument("--use_P", action="store_true", help="Fixed-mode solar P-angle correction.")
    parser.add_argument("--strip_deg", type=float, default=80.0, help="Fixed-mode central-meridian strip width.")
    parser.add_argument("--radial_alpha", type=float, default=0.0, help="Fixed-mode radial correction exponent.")
    parser.add_argument("--mu_min", type=float, default=0.30, help="Fixed-mode minimum mu.")
    parser.add_argument("--mu_power", type=float, default=1.0, help="Fixed-mode weight mu exponent.")
    parser.add_argument("--sampling", type=int, default=1, help="Fixed-mode projection sampling.")
    parser.add_argument("--roll_full", type=int, default=0, help="Fixed-mode final longitude roll in full-resolution pixels.")
    parser.add_argument("--smooth_method", choices=["gaussian", "box"], default="gaussian", help="Fixed-mode smoothing method.")
    parser.add_argument("--smooth_strength", type=float, default=4.0, help="Fixed-mode smoothing strength.")
    parser.add_argument("--threshold", type=float, default=0.0, help="Fixed-mode fitting threshold metadata.")
    add_level1_arguments(parser)

    parser.add_argument("--skip_vtk", action="store_true", help="Only compose HSOS synoptic products; skip VTK/PFSS.")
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


def choose_pfss_input(fits_dir: Path, product: str) -> Path:
    mapping = {
        "raw": fits_dir / "hsos_synoptic_raw.fits",
        "smoothed": fits_dir / "hsos_synoptic_smoothed.fits",
        "calibrated": fits_dir / "hsos_synoptic_smoothed_calibrated.fits",
    }
    path = mapping[product]
    if not path.exists():
        raise FileNotFoundError(f"Expected composed HSOS product not found: {path}")
    return path


def compose_fixed(composer_mod, composer, args):
    hsos_full, hsos_wt = composer.compose_synoptic(
        out_shape=composer.hmi_shape,
        op=args.op,
        lon_mode=args.lon_mode,
        use_B0=bool(args.use_B0),
        use_P=bool(args.use_P),
        strip_deg=float(args.strip_deg),
        radial_alpha=float(args.radial_alpha),
        mu_min=float(args.mu_min),
        mu_power=float(args.mu_power),
        sampling=int(args.sampling),
    )
    hsos_full = composer_mod.apply_op(hsos_full, args.post_op)
    hsos_wt = composer_mod.apply_op(hsos_wt, args.post_op)

    geom = composer_mod.GeometryParams(
        op=args.op,
        lon_mode=args.lon_mode,
        post_op=args.post_op,
        use_B0=bool(args.use_B0),
        use_P=bool(args.use_P),
        strip_deg=float(args.strip_deg),
        radial_alpha=float(args.radial_alpha),
        mu_min=float(args.mu_min),
        mu_power=float(args.mu_power),
        roll_search=int(args.roll_full),
        search_sigma=0.0,
        field_threshold=float(args.threshold),
        corr=float("nan"),
        fit_slope=float("nan"),
        fit_intercept=float("nan"),
        n_points=0,
        rms=float("nan"),
        score=float("nan"),
    )
    smooth = composer_mod.SmoothParams(
        method=args.smooth_method,
        strength=float(args.smooth_strength),
        threshold=float(args.threshold),
        roll_full=int(args.roll_full),
        corr_full=float("nan"),
        fit_slope_full=float("nan"),
        fit_intercept_full=float("nan"),
        n_points_full=0,
        rms_full=float("nan"),
        score_full=float("nan"),
        target_objective=float("nan"),
    )
    return geom, smooth, hsos_full, hsos_wt


def run_pipeline(args) -> list[str]:
    pipeline_started = time.perf_counter()
    composer_mod = _load_module("hsos_legacy_composer_pipeline_source", HSOS_COMPOSER_PATH)

    work_dir = Path(args.work_dir)
    fits_dir = work_dir / "fits"
    vtk_dir = work_dir / "vtk"
    support_dir = work_dir / "support"
    fits_dir.mkdir(parents=True, exist_ok=True)
    vtk_dir.mkdir(parents=True, exist_ok=True)
    support_dir.mkdir(parents=True, exist_ok=True)

    prepare_started = time.perf_counter()
    raw_paths = find_hsos_raw_files(args.input_dir, args.file_glob)
    hmi_prepared = prepare_hmi_for_legacy_reader(args.hmi, support_dir)
    composer_paths = prepare_hsos_raw_files(raw_paths, support_dir / "hsos_prepared")
    prepare_seconds = time.perf_counter() - prepare_started

    print("=" * 80)
    print("[1/2] HSOS raw full-disk FITS -> Carrington synoptic FITS products")
    print("=" * 80)
    print(f"Raw HSOS files: {len(raw_paths)}")
    print(f"HMI reference: {hmi_prepared}")

    composition_started = time.perf_counter()
    composer = composer_mod.HSOSComposerFast([str(p) for p in composer_paths], str(hmi_prepared))
    if args.mode == "search":
        geom = composer_mod.search_best_geometry_fast(composer, topk=int(args.topk))
        smooth, hsos_full, hsos_wt = composer_mod.search_target_smoothing_fast(
            composer,
            geom,
            target_corr=float(args.target_corr),
        )
    else:
        geom, smooth, hsos_full, hsos_wt = compose_fixed(composer_mod, composer, args)
    composer_mod.save_results(
        str(fits_dir),
        composer,
        geom,
        smooth,
        hsos_full,
        hsos_wt,
        target_display_a=float(args.target_a),
    )
    composition_seconds = time.perf_counter() - composition_started

    pfss_input = choose_pfss_input(fits_dir, args.product)
    standard_name = fits_dir / "hsos_synoptic_br_cea.fits"
    if pfss_input.resolve() != standard_name.resolve():
        shutil.copy2(pfss_input, standard_name)

    outputs = [str(standard_name)]
    level1_started = time.perf_counter()
    level1 = build_level1_product(
        input_fits=standard_name,
        output_dir=work_dir / "level1",
        source_name="HSOS",
        cr=args.cr,
        output_shape=(int(args.level1_nlat), int(args.level1_nlon)),
        write_png=not args.skip_level1_png,
        vabs=float(args.level1_vabs),
    )
    level1_seconds = time.perf_counter() - level1_started
    outputs.extend(level1.output_paths())
    timing_dir = work_dir / "qc"
    timing_dir.mkdir(parents=True, exist_ok=True)
    timing_path = timing_dir / "hsos_composition_timing.json"
    timing = {
        "source": "HSOS",
        "carrington_rotation": int(args.cr) if args.cr is not None else None,
        "input_route": "full-disk reconstruction",
        "raw_file_count": len(raw_paths),
        "raw_prepare_seconds": float(prepare_seconds),
        "synoptic_composition_seconds": float(composition_seconds),
        "level1_seconds": float(level1_seconds),
        "pipeline_to_level1_seconds": float(time.perf_counter() - pipeline_started),
        "composition_mode": args.mode,
        "selected_product": args.product,
    }
    with open(timing_path, "w", encoding="utf-8") as handle:
        json.dump(timing, handle, indent=2, ensure_ascii=False)
    outputs.append(str(timing_path))
    print("=" * 80)
    print("[HSOS] composed synoptic product selected for PFSS")
    print("=" * 80)
    print(standard_name)

    if args.skip_vtk:
        print("[DONE] HSOS composition only.")
        return outputs

    print("=" * 80)
    print("[2/2] HSOS synoptic FITS -> VTK outputs")
    print("=" * 80)
    vtk = _load_module("hsos_full_disk_vtk_pipeline_source", VTK_MERGED_PATH)

    if not args.skip_sphere:
        outputs.append(
            vtk.run_sphere_vtk(
                str(standard_name),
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
                str(standard_name),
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
    print("[DONE] HSOS full-disk pipeline outputs")
    print("=" * 80)
    for path in outputs:
        print(path)
    return outputs


def main() -> None:
    args = build_parser().parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
