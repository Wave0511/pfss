#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run ODR cross-calibration against HMI without modifying the existing scripts.

Default inputs are chosen from the current project layout:
  HMI  : hmi.synoptic_mr_polfil_720s.2200.Mr_polfil.fits
  GONG : middle CR2200 mrzqs FITS found under gong/zqs
  HSOS : hsos_synoptic_br_cea.fits

The fitted model is:
  HMI = intercept + slope * SOURCE

Outputs:
  - ODR-calibrated FITS maps
  - a CSV/JSON table of ODR parameters
  - diagnostic scatter and residual/map PNGs
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy import odr
from scipy.ndimage import zoom


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PairResult:
    source_name: str
    source_file: str
    output_fits: str
    intercept: float
    slope: float
    intercept_sd: float
    slope_sd: float
    r: float
    rms: float
    n_total: int
    n_odr: int
    roll_pixels: int
    flip_lr: bool
    hmi_shape: tuple[int, int]
    source_shape: tuple[int, int]
    warning: str


def read_first_image_hdu(path: str | Path, prefer_ext1: bool = False):
    path = Path(path)
    with fits.open(path, memmap=False) as hdul:
        order = list(range(len(hdul)))
        if prefer_ext1 and len(hdul) > 1:
            order = [1] + [i for i in order if i != 1]
        for idx in order:
            data = hdul[idx].data
            if data is None:
                continue
            arr = np.squeeze(np.asarray(data, dtype=np.float64))
            if arr.ndim != 2:
                continue
            arr[~np.isfinite(arr)] = np.nan
            arr[np.abs(arr) > 1e20] = np.nan
            return arr, hdul[idx].header.copy(), idx
    raise RuntimeError(f"No 2D image HDU found in {path}")


def find_gong_map(gong_root: str | Path, cr: int, select: str = "middle") -> Path | None:
    root = Path(gong_root)
    if not root.exists():
        return None

    tag = f"c{int(cr)}"
    paths = [p for p in root.rglob("*.fits") if tag in p.name.lower()]

    def key(path: Path):
        m = re.search(r"mrzqs(\d{6})t(\d{4})", path.name)
        if not m:
            return path.name
        return m.group(1), m.group(2), path.name

    paths = sorted(paths, key=key)
    if not paths:
        return None
    if select == "first":
        return paths[0]
    if select == "last":
        return paths[-1]
    return paths[len(paths) // 2]


def cea_y(header, ny: int) -> np.ndarray | None:
    keys = ("CRPIX2", "CDELT2", "CRVAL2")
    if not all(k in header for k in keys):
        return None
    return (np.arange(ny, dtype=np.float64) + 1.0 - float(header["CRPIX2"])) * float(header["CDELT2"]) + float(header["CRVAL2"])


def cea_x_degrees(header, nx: int) -> np.ndarray | None:
    keys = ("CRPIX1", "CDELT1", "CRVAL1")
    if not all(k in header for k in keys):
        return None
    return (np.arange(nx, dtype=np.float64) + 1.0 - float(header["CRPIX1"])) * float(header["CDELT1"]) + float(header["CRVAL1"])


def cea_lat_degrees(header, shape: tuple[int, int]) -> np.ndarray:
    y = cea_y(header, shape[0])
    if y is None:
        return np.linspace(-90.0, 90.0, shape[0], dtype=np.float64)
    y = np.clip(y, -1.0, 1.0)
    return np.degrees(np.arcsin(y))


def periodic_interp_lon(row: np.ndarray, lon_src: np.ndarray, lon_dst: np.ndarray) -> np.ndarray:
    good = np.isfinite(row) & np.isfinite(lon_src)
    if good.sum() < 2:
        return np.full(lon_dst.shape, np.nan, dtype=np.float64)

    lon = np.mod(lon_src[good], 360.0)
    vals = row[good]
    order = np.argsort(lon)
    lon = lon[order]
    vals = vals[order]

    uniq_lon, uniq_idx = np.unique(lon, return_index=True)
    lon = uniq_lon
    vals = vals[uniq_idx]
    if lon.size < 2:
        return np.full(lon_dst.shape, np.nan, dtype=np.float64)

    lon_ext = np.concatenate([lon - 360.0, lon, lon + 360.0])
    vals_ext = np.concatenate([vals, vals, vals])
    dst = np.mod(lon_dst, 360.0)
    return np.interp(dst, lon_ext, vals_ext)


def regrid_hmi_to_source(hmi: np.ndarray, hmi_header, source_header, source_shape):
    if hmi.shape == tuple(source_shape):
        return hmi.astype(np.float64, copy=True)

    x_src = cea_x_degrees(hmi_header, hmi.shape[1])
    y_src = cea_y(hmi_header, hmi.shape[0])
    x_dst = cea_x_degrees(source_header, source_shape[1])
    y_dst = cea_y(source_header, source_shape[0])
    if x_src is not None and y_src is not None and x_dst is not None and y_dst is not None:
        lon_resampled = np.empty((hmi.shape[0], source_shape[1]), dtype=np.float64)
        for row in range(hmi.shape[0]):
            lon_resampled[row, :] = periodic_interp_lon(hmi[row, :], x_src, x_dst)

        order = np.argsort(y_src)
        y_sorted = y_src[order]
        lon_resampled = lon_resampled[order, :]
        out = np.empty(source_shape, dtype=np.float64)
        for col in range(source_shape[1]):
            vals = lon_resampled[:, col]
            good = np.isfinite(vals)
            if good.sum() < 2:
                out[:, col] = np.nan
            else:
                out[:, col] = np.interp(y_dst, y_sorted[good], vals[good], left=np.nan, right=np.nan)
        return out

    factor_y = source_shape[0] / hmi.shape[0]
    factor_x = source_shape[1] / hmi.shape[1]
    return zoom(hmi, (factor_y, factor_x), order=1).astype(np.float64)


def downsample_for_alignment(data: np.ndarray, max_shape=(180, 360)) -> np.ndarray:
    ny, nx = data.shape
    zy = min(1.0, max_shape[0] / ny)
    zx = min(1.0, max_shape[1] / nx)
    if zy == 1.0 and zx == 1.0:
        return data
    return zoom(data, (zy, zx), order=1)


def corr_for_mask(x: np.ndarray, y: np.ndarray, clip: float, lat_mask: np.ndarray | None = None) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if clip > 0:
        mask &= (np.abs(x) <= clip) & (np.abs(y) <= clip)
    if lat_mask is not None:
        mask &= lat_mask[:, None]
    if mask.sum() < 100:
        return float("nan")
    xv = x[mask].ravel()
    yv = y[mask].ravel()
    sx = np.std(xv)
    sy = np.std(yv)
    if sx <= 0 or sy <= 0:
        return float("nan")
    return float(np.corrcoef(xv, yv)[0, 1])


def auto_align_source(source: np.ndarray, hmi_ref: np.ndarray, clip: float, enabled: bool = True):
    if not enabled:
        return source, 0, False, corr_for_mask(source, hmi_ref, clip)

    small_source = downsample_for_alignment(source)
    small_hmi = downsample_for_alignment(hmi_ref, max_shape=small_source.shape)
    if small_source.shape != small_hmi.shape:
        small_hmi = zoom(
            hmi_ref,
            (small_source.shape[0] / hmi_ref.shape[0], small_source.shape[1] / hmi_ref.shape[1]),
            order=1,
        )

    best = (-np.inf, 0, False)
    nx_small = small_source.shape[1]
    for flip in (False, True):
        test = np.fliplr(small_source) if flip else small_source
        for roll in range(nx_small):
            r = corr_for_mask(np.roll(test, roll, axis=1), small_hmi, clip)
            if np.isfinite(r) and r > best[0]:
                best = (r, roll, flip)

    scale = source.shape[1] / nx_small
    center = int(round(best[1] * scale)) % source.shape[1]
    step = max(1, int(math.ceil(scale)))
    base = np.fliplr(source) if best[2] else source

    refined = (-np.inf, center)
    for roll in range(center - 2 * step, center + 2 * step + 1):
        r = corr_for_mask(np.roll(base, roll, axis=1), hmi_ref, clip)
        if np.isfinite(r) and r > refined[0]:
            refined = (r, roll % source.shape[1])

    aligned = np.roll(base, refined[1], axis=1)
    return aligned, int(refined[1]), bool(best[2]), float(refined[0])


def select_fit_pixels(source: np.ndarray, hmi_ref: np.ndarray, header, clip: float, lat_limit: float):
    mask = np.isfinite(source) & np.isfinite(hmi_ref)
    if clip > 0:
        mask &= (np.abs(source) <= clip) & (np.abs(hmi_ref) <= clip)
    if lat_limit < 90.0:
        lat = cea_lat_degrees(header, source.shape)
        mask &= (np.abs(lat) <= lat_limit)[:, None]
    x = source[mask].ravel()
    y = hmi_ref[mask].ravel()
    return x, y


def odr_linear_fit(x: np.ndarray, y: np.ndarray, max_points: int, seed: int):
    n_total = x.size
    if n_total < 10:
        raise RuntimeError("Not enough valid pixels for ODR")
    if n_total > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_total, size=max_points, replace=False)
        x_fit = x[idx]
        y_fit = y[idx]
    else:
        x_fit = x
        y_fit = y

    slope0, intercept0 = np.polyfit(x_fit, y_fit, 1)

    def model(beta, xx):
        return beta[0] + beta[1] * xx

    data = odr.Data(x_fit, y_fit)
    odr_model = odr.Model(model)
    runner = odr.ODR(data, odr_model, beta0=[float(intercept0), float(slope0)], maxit=200)
    output = runner.run()
    intercept, slope = output.beta
    intercept_sd, slope_sd = output.sd_beta
    return float(intercept), float(slope), float(intercept_sd), float(slope_sd), int(x_fit.size)


def build_output_header(shape, source_name: str, cr: int):
    ny, nx = shape
    hdr = fits.Header()
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = int(nx)
    hdr["NAXIS2"] = int(ny)
    hdr["CTYPE1"] = "CRLN-CEA"
    hdr["CTYPE2"] = "CRLT-CEA"
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "sinlat"
    hdr["CRPIX1"] = 1.0
    hdr["CRPIX2"] = 1.0
    hdr["CRVAL1"] = 0.0
    hdr["CRVAL2"] = -1.0
    hdr["CDELT1"] = 360.0 / float(nx)
    hdr["CDELT2"] = 2.0 / float(ny)
    hdr["BUNIT"] = "G"
    hdr["CAR_ROT"] = int(cr)
    hdr["HISTORY"] = f"{source_name} calibrated to HMI with scipy.odr linear fit."
    return hdr


def robust_limit(*arrays, percentile=99.0, default=25.0):
    vals = []
    for arr in arrays:
        finite = np.isfinite(arr)
        if np.any(finite):
            vals.append(np.abs(arr[finite]))
    if not vals:
        return default
    joined = np.concatenate(vals)
    value = float(np.nanpercentile(joined, percentile))
    return value if np.isfinite(value) and value > 0 else default


def plot_diagnostics(out_dir: Path, name: str, source: np.ndarray, hmi_ref: np.ndarray, calibrated: np.ndarray,
                     intercept: float, slope: float, r: float, rms: float, clip: float):
    residual = hmi_ref - calibrated
    x = source[np.isfinite(source) & np.isfinite(hmi_ref)].ravel()
    y = hmi_ref[np.isfinite(source) & np.isfinite(hmi_ref)].ravel()
    if clip > 0:
        keep = (np.abs(x) <= clip) & (np.abs(y) <= clip)
        x = x[keep]
        y = y[keep]
    if x.size > 200_000:
        rng = np.random.default_rng(2026)
        idx = rng.choice(x.size, size=200_000, replace=False)
        x_plot = x[idx]
        y_plot = y[idx]
    else:
        x_plot = x
        y_plot = y

    fig, ax = plt.subplots(figsize=(6, 5.5))
    hb = ax.hexbin(x_plot, y_plot, gridsize=120, bins="log", mincnt=1)
    xx = np.linspace(-clip, clip, 200) if clip > 0 else np.linspace(np.nanmin(x_plot), np.nanmax(x_plot), 200)
    ax.plot(xx, intercept + slope * xx, color="red", lw=2, label="ODR fit")
    ax.plot(xx, xx, color="black", ls="--", lw=1, label="1:1")
    if clip > 0:
        ax.set_xlim(-clip, clip)
        ax.set_ylim(-clip, clip)
    ax.set_xlabel(f"{name} Br (G)")
    ax.set_ylabel("HMI Br (G)")
    ax.set_title(f"{name} -> HMI ODR")
    ax.text(
        0.03,
        0.97,
        f"HMI = {intercept:.4f} + {slope:.4f} x\nr = {r:.4f}\nRMS = {rms:.4f} G\nN = {x.size}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.7"),
    )
    fig.colorbar(hb, ax=ax, label="log N")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name.lower()}_odr_scatter.png", dpi=180)
    plt.close(fig)

    vlim = robust_limit(source, hmi_ref, calibrated, percentile=99.0, default=25.0)
    rlim = robust_limit(residual, percentile=99.0, default=10.0)
    extent = [0, 360, -90, 90]
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), constrained_layout=True)
    panels = [
        (calibrated, f"{name} ODR-calibrated to HMI", "gray", -vlim, vlim),
        (hmi_ref, "HMI reference on source grid", "gray", -vlim, vlim),
        (residual, "HMI - calibrated source", "coolwarm", -rlim, rlim),
    ]
    for ax, (arr, title, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(arr, origin="lower", aspect="auto", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_ylabel("Latitude (deg)")
        ax.set_xlim(0, 360)
        ax.set_ylim(-90, 90)
        fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01, label="Br (G)")
    axes[-1].set_xlabel("Carrington Longitude (deg)")
    fig.savefig(out_dir / f"{name.lower()}_odr_maps.png", dpi=180)
    plt.close(fig)


def run_pair(args, source_name: str, source_path: Path, hmi: np.ndarray, hmi_header) -> PairResult:
    source, source_header, _ = read_first_image_hdu(source_path)
    hmi_ref = regrid_hmi_to_source(hmi, hmi_header, source_header, source.shape)
    source_aligned, roll, flip_lr, align_r = auto_align_source(source, hmi_ref, args.clip, enabled=not args.no_auto_align)

    x, y = select_fit_pixels(source_aligned, hmi_ref, source_header, args.clip, args.lat_limit)
    intercept, slope, intercept_sd, slope_sd, n_odr = odr_linear_fit(x, y, args.max_odr_points, args.seed)
    calibrated = intercept + slope * source_aligned
    residual = y - (intercept + slope * x)
    r = float(np.corrcoef(x, y)[0, 1]) if x.size > 2 else float("nan")
    rms = float(np.sqrt(np.mean(residual ** 2))) if residual.size else float("nan")

    warning = ""
    if not np.isfinite(r) or r < args.warn_r:
        warning = (
            f"Low correlation after alignment (r={r:.4f}, alignment_r={align_r:.4f}). "
            "Check that this source map is the intended already-aligned CR map."
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fits = out_dir / f"{source_name.lower()}_cr{args.cr}_odr_to_hmi.fits"
    hdr = build_output_header(calibrated.shape, source_name, args.cr)
    hdr["ODR_A"] = (float(intercept), "intercept in HMI = a + b * source")
    hdr["ODR_B"] = (float(slope), "slope in HMI = a + b * source")
    hdr["ODR_R"] = (float(r), "Pearson r for selected pixels")
    hdr["ODR_RMS"] = (float(rms), "RMS residual in Gauss")
    hdr["ROLLPIX"] = (int(roll), "longitude roll applied before ODR")
    hdr["FLIPLR"] = (bool(flip_lr), "left-right flip applied before ODR")
    hdr["SRCFILE"] = Path(source_path).name
    fits.writeto(out_fits, calibrated.astype(np.float32), header=hdr, overwrite=True)

    hmi_out = out_dir / f"hmi_reference_on_{source_name.lower()}_grid_cr{args.cr}.fits"
    fits.writeto(hmi_out, hmi_ref.astype(np.float32), header=hdr, overwrite=True)

    plot_diagnostics(out_dir, source_name, source_aligned, hmi_ref, calibrated, intercept, slope, r, rms, args.clip)

    return PairResult(
        source_name=source_name,
        source_file=str(source_path),
        output_fits=str(out_fits),
        intercept=intercept,
        slope=slope,
        intercept_sd=intercept_sd,
        slope_sd=slope_sd,
        r=r,
        rms=rms,
        n_total=int(x.size),
        n_odr=int(n_odr),
        roll_pixels=int(roll),
        flip_lr=bool(flip_lr),
        hmi_shape=tuple(hmi.shape),
        source_shape=tuple(source.shape),
        warning=warning,
    )


def write_tables(out_dir: Path, results: list[PairResult]):
    csv_path = out_dir / "odr_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Pair",
            "intercept_a",
            "slope_b",
            "intercept_sd",
            "slope_sd",
            "r",
            "RMS_G",
            "N_total",
            "N_ODR",
            "roll_pixels",
            "flip_lr",
            "output_fits",
            "warning",
        ])
        for item in results:
            writer.writerow([
                f"{item.source_name} -> HMI",
                f"{item.intercept:.8g}",
                f"{item.slope:.8g}",
                f"{item.intercept_sd:.8g}",
                f"{item.slope_sd:.8g}",
                f"{item.r:.8g}",
                f"{item.rms:.8g}",
                item.n_total,
                item.n_odr,
                item.roll_pixels,
                item.flip_lr,
                item.output_fits,
                item.warning,
            ])

    json_path = out_dir / "odr_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2, ensure_ascii=False)
    return csv_path, json_path


def build_parser():
    parser = argparse.ArgumentParser(description="Compute ODR calibration maps against HMI.")
    parser.add_argument("--cr", type=int, default=2200, help="Carrington rotation label for outputs.")
    parser.add_argument("--hmi", default=str(PROJECT_ROOT / "hmi.synoptic_mr_polfil_720s.2200.Mr_polfil.fits"))
    parser.add_argument("--gong", default=None, help="Explicit GONG synoptic FITS. If omitted, auto-select from --gong-root.")
    parser.add_argument("--gong-root", default=str(PROJECT_ROOT / "gong" / "zqs"))
    parser.add_argument("--gong-select", choices=["first", "middle", "last"], default="middle")
    parser.add_argument("--hsos", default=str(PROJECT_ROOT / "hsos_synoptic_br_cea.fits"), help="Explicit HSOS synoptic FITS.")
    parser.add_argument("--skip-gong", action="store_true")
    parser.add_argument("--skip-hsos", action="store_true")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "odr_pipeline" / "runs" / "cr2200_odr"))
    parser.add_argument("--clip", type=float, default=25.0, help="Use pixels with |Br| <= clip in both maps; <=0 disables.")
    parser.add_argument("--lat-limit", type=float, default=90.0, help="Use |latitude| <= this value for fitting.")
    parser.add_argument("--max-odr-points", type=int, default=200000, help="Maximum sampled pixels passed to scipy.odr.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-auto-align", action="store_true", help="Disable automatic flip/roll search before ODR.")
    parser.add_argument("--warn-r", type=float, default=0.5, help="Write a warning when final r is below this value.")
    return parser


def main():
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hmi, hmi_header, _ = read_first_image_hdu(args.hmi, prefer_ext1=True)
    results: list[PairResult] = []

    if not args.skip_gong:
        gong_path = Path(args.gong) if args.gong else find_gong_map(args.gong_root, args.cr, args.gong_select)
        if gong_path is None:
            print("[WARN] No GONG FITS found; skipping GONG.")
        else:
            print(f"[GONG] {gong_path}")
            results.append(run_pair(args, "GONG", Path(gong_path), hmi, hmi_header))

    if not args.skip_hsos:
        hsos_path = Path(args.hsos)
        if not hsos_path.exists():
            print(f"[WARN] HSOS FITS not found: {hsos_path}; skipping HSOS.")
        else:
            print(f"[HSOS] {hsos_path}")
            results.append(run_pair(args, "HSOS", hsos_path, hmi, hmi_header))

    if not results:
        raise RuntimeError("No ODR pairs were processed.")

    csv_path, json_path = write_tables(out_dir, results)
    print("\n[DONE] ODR outputs")
    print(csv_path)
    print(json_path)
    for result in results:
        print(
            f"{result.source_name} -> HMI: "
            f"HMI = {result.intercept:.6f} + {result.slope:.6f} * {result.source_name}, "
            f"r={result.r:.4f}, RMS={result.rms:.4f} G, N={result.n_total}"
        )
        if result.warning:
            print(f"[WARN] {result.warning}")


if __name__ == "__main__":
    main()
