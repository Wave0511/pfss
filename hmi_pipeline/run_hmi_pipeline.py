# -*- coding: utf-8 -*-
"""
HMI polfil synoptic-FITS to PFSS/VTK pipeline.

Default HMI data source:
    JSOC series hmi.synoptic_mr_polfil_720s

Pipeline:
    HMI polfil synoptic FITS
      -> photospheric sphere VTP
      -> PFSS magnetic field-line VTP
      -> QC JSON
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VTK_MERGED_PATH = PROJECT_ROOT / "hsoc_pfss_to_vtk_merged.py"
HMI_DOWNLOADER_PATH = PROJECT_ROOT / "hmi_pipeline" / "download_hmi_synoptic.py"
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


def _timestamp_key(path: Path):
    return path.name.lower(), str(path.parent).lower()


def find_hmi_polfil_fits(hmi_root: str | Path, cr: int | None = None, select: str = "middle") -> Path:
    roots = []
    root = Path(hmi_root)
    if root.exists():
        roots.append(root)
    roots.append(PROJECT_ROOT)
    roots.append(PROJECT_ROOT / "hmi_pipeline" / "downloads" / "synoptic")

    candidates: list[Path] = []
    for item in roots:
        if not item.exists():
            continue
        for pattern in ("hmi.synoptic_mr_polfil_720s*.fits", "*Mr_polfil*.fits", "*polfil*.fits"):
            candidates.extend(item.rglob(pattern))

    candidates = sorted(set(candidates), key=_timestamp_key)
    if cr is not None:
        cr_text = str(int(cr))
        candidates = [p for p in candidates if cr_text in p.name or cr_text in str(p.parent)]

    if not candidates:
        detail = f" for CR {cr}" if cr is not None else ""
        searched = ", ".join(str(p) for p in roots)
        raise FileNotFoundError(f"No HMI polfil FITS files found{detail}. Searched: {searched}")

    if select == "first":
        return candidates[0]
    if select == "last":
        return candidates[-1]
    if select == "middle":
        return candidates[len(candidates) // 2]
    raise ValueError(f"Unknown --select value: {select}")


def read_first_2d_image(path: str | Path):
    with fits.open(path, memmap=False) as hdul:
        for idx, hdu in enumerate(hdul):
            data = hdu.data
            if data is None:
                continue
            arr = np.squeeze(np.asarray(data, dtype=np.float64))
            if arr.ndim == 2:
                arr[~np.isfinite(arr)] = np.nan
                return arr, hdu.header.copy(), idx
    raise ValueError(f"No 2D image HDU found in {path}")


def infer_cr_from_path(path: str | Path) -> int | None:
    text = str(path)
    patterns = [
        r"hmi\.synoptic_mr_polfil_720s\.(\d{4})",
        r"hmi\.Synoptic_Mr\.(\d{4})",
        r"CR[_\-]?(\d{4})",
        r"cr[_\-]?(\d{4})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
    return None


def write_qc_json(path: Path, source_file: Path, instrument: str, cr: int | None) -> Path:
    data, header, hdu_index = read_first_2d_image(path)
    cr_value = cr if cr is not None else infer_cr_from_path(source_file)
    finite = np.isfinite(data)
    finite_values = data[finite]
    if finite_values.size:
        stats = {
            "min": float(np.nanmin(finite_values)),
            "max": float(np.nanmax(finite_values)),
            "mean": float(np.nanmean(finite_values)),
            "std": float(np.nanstd(finite_values)),
        }
    else:
        stats = {"min": None, "max": None, "mean": None, "std": None}

    qc = {
        "instrument": instrument,
        "cr": int(cr_value) if cr_value is not None else None,
        "formal_source": "JSOC series hmi.synoptic_mr_polfil_720s",
        "source_file": str(source_file),
        "pipeline_input_file": str(path),
        "image_hdu_index": int(hdu_index),
        "shape": [int(data.shape[0]), int(data.shape[1])],
        "ctype1": header.get("CTYPE1"),
        "ctype2": header.get("CTYPE2"),
        "bunit": header.get("BUNIT"),
        "date_obs": header.get("DATE-OBS"),
        "finite_fraction": float(finite.sum() / finite.size),
        **stats,
    }

    qc_path = path.parent.parent / "qc" / "hmi_qc.json"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    with open(qc_path, "w", encoding="utf-8") as handle:
        json.dump(qc, handle, indent=2, ensure_ascii=False)
    return qc_path


def downsample_2d_mean(data: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    out_ny, out_nx = out_shape
    ny, nx = data.shape
    if (ny, nx) == (out_ny, out_nx):
        return data.astype(np.float32, copy=True)

    if ny % out_ny == 0 and nx % out_nx == 0:
        by = ny // out_ny
        bx = nx // out_nx
        reshaped = data.reshape(out_ny, by, out_nx, bx)
        return np.nanmean(reshaped, axis=(1, 3)).astype(np.float32)

    from scipy.ndimage import zoom

    return zoom(data, (out_ny / ny, out_nx / nx), order=1).astype(np.float32)


def write_pfss_input_map(input_map: Path, fits_dir: Path, nlat: int, nlon: int, enabled: bool = True) -> Path:
    if not enabled:
        return input_map

    data, header, _ = read_first_2d_image(input_map)
    if data.shape == (int(nlat), int(nlon)):
        return input_map

    downsampled = downsample_2d_mean(data, (int(nlat), int(nlon)))
    hdr = header.copy()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = int(nlon)
    hdr["NAXIS2"] = int(nlat)
    hdr["CTYPE1"] = "CRLN-CEA"
    hdr["CTYPE2"] = "CRLT-CEA"
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "sinlat"
    hdr["CRPIX1"] = 1.0
    hdr["CRPIX2"] = 1.0
    hdr["CRVAL1"] = 0.0
    hdr["CRVAL2"] = -1.0
    hdr["CDELT1"] = 360.0 / float(nlon)
    hdr["CDELT2"] = 2.0 / float(nlat)
    hdr["HISTORY"] = f"Downsampled for PFSS field-line tracing from {data.shape} to {(int(nlat), int(nlon))}."

    out_path = fits_dir / f"{input_map.stem}_pfss_{int(nlat)}x{int(nlon)}.fits"
    fits.writeto(out_path, downsampled, header=hdr, overwrite=True)
    return out_path


def lat_from_cea_header(header, ny: int) -> np.ndarray:
    y = np.arange(ny, dtype=float) + 1.0
    crpix2 = float(header.get("CRPIX2", 1.0))
    cdelt2 = float(header.get("CDELT2", 2.0 / max(ny, 1)))
    crval2 = float(header.get("CRVAL2", -1.0))
    sine_lat = (y - crpix2) * cdelt2 + crval2
    sine_lat = np.clip(sine_lat, -1.0, 1.0)
    return np.degrees(np.arcsin(sine_lat))


def ensure_south_at_bottom(data: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if lat_deg[0] > lat_deg[-1]:
        return np.flipud(data), lat_deg[::-1]
    return data, lat_deg


def fill_nans_by_column(data: np.ndarray) -> np.ndarray:
    out = data.copy()
    nlat, nlon = out.shape
    for j in range(nlon):
        col = out[:, j]
        idx = np.where(np.isfinite(col))[0]
        if idx.size == 0:
            out[:, j] = 0.0
            continue

        first = int(idx[0])
        last = int(idx[-1])
        if first > 0:
            out[:first, j] = col[first]
        if last < nlat - 1:
            out[last + 1 :, j] = col[last]

        gaps = np.where(np.diff(idx) > 1)[0]
        for gap_idx in gaps:
            a = int(idx[gap_idx])
            b = int(idx[gap_idx + 1])
            gap = b - a
            out[a + 1 : b, j] = col[a] + (col[b] - col[a]) * (np.arange(1, gap) / float(gap))
    return out


def write_synoptic_magnetogram_png(
    input_map: Path,
    figure_dir: Path,
    vabs: float = 25.0,
    dpi: int = 150,
    gap_fill: bool = True,
) -> Path:
    data, header, _ = read_first_2d_image(input_map)
    ny, _ = data.shape

    ctype2 = str(header.get("CTYPE2", "")).upper()
    cunit2 = str(header.get("CUNIT2", "")).lower()
    if "CEA" in ctype2 or "sine" in cunit2 or "sin" in cunit2:
        lat_deg = lat_from_cea_header(header, ny)
    else:
        lat_deg = np.linspace(-90.0, 90.0, ny)
    data, _ = ensure_south_at_bottom(data, lat_deg)

    if gap_fill:
        data = fill_nans_by_column(data)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    out_path = figure_dir / "hmi_synoptic_map.png"

    plt.figure(figsize=(12, 4), dpi=int(dpi))
    plt.imshow(
        data,
        origin="lower",
        extent=(0, 360, -90, 90),
        aspect="auto",
        cmap="RdBu_r",
        vmin=-float(vabs),
        vmax=float(vabs),
    )
    plt.colorbar(label="Br (G)")
    plt.xlabel("Carrington Longitude (deg)")
    plt.ylabel("Latitude (deg)")
    plt.yticks([-90, -60, -30, 0, 30, 60, 90])
    plt.title("HMI Synoptic Br (CEA)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=int(dpi))
    plt.close()
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run HMI hmi.synoptic_mr_polfil_720s FITS -> sphere VTK + PFSS field-line VTK."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--map", type=str, help="Explicit local HMI polfil FITS file.")
    source.add_argument("--cr", type=int, help="Carrington rotation number, used to find/download HMI polfil FITS.")

    parser.add_argument(
        "--hmi_root",
        default="hmi_pipeline/downloads/synoptic",
        help="Directory containing downloaded HMI polfil FITS files.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download hmi.synoptic_mr_polfil_720s via JSOC/Fido before selecting the input file.",
    )
    parser.add_argument("--email", default=None, help="JSOC email for --download. Can also use JSOC_EMAIL.")
    parser.add_argument("--overwrite_download", action="store_true", help="Overwrite existing downloaded HMI files.")
    parser.add_argument(
        "--select",
        choices=["first", "middle", "last"],
        default="middle",
        help="Which matching HMI FITS to use when --cr is provided.",
    )
    parser.add_argument(
        "--work_dir",
        default="hmi_pipeline/runs/hmi_run",
        help="Pipeline output directory. Subfolders fits/, vtk/, and qc/ will be created under it.",
    )
    parser.add_argument(
        "--no_copy_input",
        action="store_true",
        help="Use the selected HMI FITS in place instead of copying it into <work_dir>/fits.",
    )

    parser.add_argument("--skip_figures", action="store_true", help="Do not generate 2D magnetogram PNG figures.")
    parser.add_argument("--magnetogram_vabs", type=float, default=25.0, help="Symmetric Br color range for HMI magnetogram PNG.")
    parser.add_argument("--figure_dpi", type=int, default=150, help="DPI for generated HMI magnetogram PNG.")
    parser.add_argument("--no_gap_fill", action="store_true", help="Disable column-wise NaN filling for magnetogram PNG.")
    add_level1_arguments(parser)

    parser.add_argument("--skip_sphere", action="store_true", help="Do not generate the photospheric sphere VTK.")
    parser.add_argument("--sphere_radius", type=float, default=1.0, help="Sphere radius in Rsun.")
    parser.add_argument("--no_balance_flux", action="store_true", help="Disable net-flux balance correction for sphere VTK.")
    parser.add_argument("--no_smooth_zero_band", action="store_true", help="Disable near-zero longitude band smoothing.")
    parser.add_argument("--zero_band_thresh", type=float, default=0.5, help="Near-zero longitude band threshold in Gauss.")
    parser.add_argument("--zero_band_min_frac", type=float, default=0.95, help="Minimum fraction for zero-band detection.")

    parser.add_argument("--skip_field_lines", action="store_true", help="Do not generate PFSS field-line VTK.")
    parser.add_argument(
        "--no_pfss_downsample",
        action="store_true",
        help="Use the original high-resolution HMI map for PFSS field-line tracing.",
    )
    parser.add_argument("--pfss_nlat", type=int, default=360, help="HMI PFSS field-line input latitude pixels.")
    parser.add_argument("--pfss_nlon", type=int, default=720, help="HMI PFSS field-line input longitude pixels.")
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
            raise FileNotFoundError(f"HMI FITS file not found: {path}")
        return path

    if args.download:
        downloader = _load_module("hmi_downloader_pipeline_source", HMI_DOWNLOADER_PATH)
        email = args.email
        if email is None:
            import os

            email = os.environ.get("JSOC_EMAIL")
        if not email:
            raise ValueError("Provide --email or set JSOC_EMAIL when using --download.")
        downloader.download_cr_fido(
            int(args.cr),
            Path(args.hmi_root),
            email,
            "hmi.synoptic_mr_polfil_720s",
            overwrite=bool(args.overwrite_download),
        )

    return find_hmi_polfil_fits(args.hmi_root, cr=int(args.cr), select=args.select)


def run_pipeline(args) -> list[str]:
    vtk = _load_module("hmi_vtk_pipeline_source", VTK_MERGED_PATH)

    work_dir = Path(args.work_dir)
    fits_dir = work_dir / "fits"
    vtk_dir = work_dir / "vtk"
    figure_dir = work_dir / "figures"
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
    print("[HMI] selected hmi.synoptic_mr_polfil_720s FITS")
    print("=" * 80)
    print(input_map)

    level1 = build_level1_product(
        input_fits=input_map,
        output_dir=work_dir / "level1",
        source_name="HMI",
        cr=args.cr,
        output_shape=(int(args.level1_nlat), int(args.level1_nlon)),
        write_png=not args.skip_level1_png,
        vabs=float(args.level1_vabs),
    )
    outputs.extend(level1.output_paths())

    qc_path = write_qc_json(input_map, selected_map, "HMI", args.cr)
    outputs.append(str(qc_path))

    if not args.skip_figures:
        figure_path = write_synoptic_magnetogram_png(
            input_map,
            figure_dir,
            vabs=float(args.magnetogram_vabs),
            dpi=int(args.figure_dpi),
            gap_fill=not args.no_gap_fill,
        )
        outputs.append(str(figure_path))

    pfss_input_map = write_pfss_input_map(
        input_map,
        fits_dir,
        int(args.pfss_nlat),
        int(args.pfss_nlon),
        enabled=not args.no_pfss_downsample and not args.skip_field_lines,
    )
    if pfss_input_map != input_map:
        outputs.append(str(pfss_input_map))

    print("=" * 80)
    print("[VTK] HMI synoptic FITS -> VTK outputs")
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
                str(pfss_input_map),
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
    print("[DONE] HMI pipeline outputs")
    print("=" * 80)
    for path in outputs:
        print(path)
    return outputs


def main() -> None:
    args = build_parser().parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
