"""Diagnose the fixed Carrington-longitude convention of official HSOS maps."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_map(path: Path) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        hdu = next(
            (item for item in hdul if item.data is not None and getattr(item.data, "ndim", 0) == 2),
            None,
        )
        if hdu is None:
            raise ValueError(f"No 2D FITS image found: {path}")
        return np.asarray(hdu.data, dtype=np.float64)


def block_average(data: np.ndarray, block: int) -> np.ndarray:
    nlat = data.shape[0] // block
    nlon = data.shape[1] // block
    trimmed = data[: nlat * block, : nlon * block]
    return np.nanmean(trimmed.reshape(nlat, block, nlon, block), axis=(1, 3))


def latitude_centers(nlat: int) -> np.ndarray:
    sine_latitude = np.linspace(-1.0 + 1.0 / nlat, 1.0 - 1.0 / nlat, nlat)
    return np.rad2deg(np.arcsin(np.clip(sine_latitude, -1.0, 1.0)))


def standardize(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = data[mask]
    center = float(np.nanmedian(values))
    scale = float(np.nanstd(values))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Cannot standardize a constant or invalid map")
    return (data - center) / scale


def metrics(reference: np.ndarray, candidate: np.ndarray, latitude_limit: float) -> dict:
    latitude = latitude_centers(reference.shape[0])
    mask = (
        np.isfinite(reference)
        & np.isfinite(candidate)
        & (np.abs(latitude) <= latitude_limit)[:, None]
    )
    ref = standardize(reference, mask)
    src = standardize(candidate, mask)
    x = ref[mask]
    y = src[mask]
    return {
        "n": int(x.size),
        "pearson_r": float(np.corrcoef(x, y)[0, 1]),
        "spearman_rho": float(spearmanr(x, y).statistic),
        "standardized_rmse": float(np.sqrt(np.mean((x - y) ** 2))),
    }


def transformed(data: np.ndarray, flip_longitude: bool, polarity: int, roll_pixels: int) -> np.ndarray:
    result = np.fliplr(data) if flip_longitude else data
    result = float(polarity) * result
    return np.roll(result, int(roll_pixels), axis=1)


def evaluate(reference_name: str, reference: np.ndarray, hsos: np.ndarray, latitude_limit: float,
             max_roll: int) -> list[dict]:
    rows: list[dict] = []
    for flip_longitude in (False, True):
        for polarity in (1, -1):
            for roll_pixels in range(-max_roll, max_roll + 1):
                row = metrics(
                    reference,
                    transformed(hsos, flip_longitude, polarity, roll_pixels),
                    latitude_limit,
                )
                row.update(
                    {
                        "reference": reference_name,
                        "flip_longitude": flip_longitude,
                        "polarity": polarity,
                        "roll_block_pixels": int(roll_pixels),
                    }
                )
                rows.append(row)
    return rows


def longitude_profile(data: np.ndarray, latitude_limit: float) -> np.ndarray:
    latitude = latitude_centers(data.shape[0])
    selected = data[np.abs(latitude) <= latitude_limit]
    profile = np.nanmean(np.abs(selected), axis=0)
    return (profile - np.nanmean(profile)) / np.nanstd(profile)


def plot_diagnostics(path: Path, hmi: np.ndarray, gong: np.ndarray, hsos: np.ndarray,
                     corrected_hsos: np.ndarray, latitude_limit: float, summary: dict) -> None:
    arrays = [hmi, gong, hsos, corrected_hsos]
    names = ["HMI reference", "GONG reference", "HSOS as stored", "HSOS fixed convention"]
    normalized = []
    for array in arrays:
        latitude = latitude_centers(array.shape[0])
        mask = np.isfinite(array) & (np.abs(latitude) <= latitude_limit)[:, None]
        normalized.append(standardize(array, mask))

    figure, axes = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)
    extent = (0.0, 360.0, -90.0, 90.0)
    for axis, array, name in zip(axes.flat[:4], normalized, names):
        image = axis.imshow(array, origin="lower", extent=extent, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
        axis.set_title(name)
        axis.set_xlabel("Carrington longitude (deg)")
        axis.set_ylabel("Latitude (deg)")
        figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02, label="Standardized Br")

    profile_axis = axes.flat[4]
    longitude = np.linspace(0.0, 360.0, hmi.shape[1], endpoint=False)
    for array, name in zip(arrays, names):
        profile_axis.plot(longitude, longitude_profile(array, latitude_limit), lw=1.2, label=name)
    profile_axis.set_title(f"Latitude-averaged |Br| profiles (|lat| <= {latitude_limit:g} deg)")
    profile_axis.set_xlabel("Carrington longitude (deg)")
    profile_axis.set_ylabel("Standardized profile")
    profile_axis.legend(fontsize=8)

    text_axis = axes.flat[5]
    text_axis.axis("off")
    lines = [
        "Orientation decision",
        f"flip_longitude = {summary['recommended']['flip_longitude']}",
        f"polarity = {summary['recommended']['polarity']:+d}",
        f"roll = {summary['recommended']['roll_block_pixels']} block pixels",
        "",
        f"HMI-HSOS r: {summary['hmi_hsos_original']['pearson_r']:.3f} -> "
        f"{summary['hmi_hsos_recommended']['pearson_r']:.3f}",
        f"GONG-HSOS r: {summary['gong_hsos_original']['pearson_r']:.3f} -> "
        f"{summary['gong_hsos_recommended']['pearson_r']:.3f}",
        f"HMI-GONG baseline r: {summary['hmi_gong_baseline']['pearson_r']:.3f}",
        "",
        "Diagnostic smoothing/averaging only; science FITS unchanged.",
    ]
    text_axis.text(0.03, 0.97, "\n".join(lines), va="top", family="monospace", fontsize=11)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run(args) -> dict:
    hmi = block_average(gaussian_filter(read_map(Path(args.hmi)), args.sigma), args.block)
    gong = block_average(gaussian_filter(read_map(Path(args.gong)), args.sigma), args.block)
    hsos = block_average(gaussian_filter(read_map(Path(args.hsos)), args.sigma), args.block)
    if not (hmi.shape == gong.shape == hsos.shape):
        raise ValueError(f"Common Level 1 shapes are required: HMI={hmi.shape}, GONG={gong.shape}, HSOS={hsos.shape}")

    rows = evaluate("HMI", hmi, hsos, args.latitude_limit, args.max_roll)
    rows.extend(evaluate("GONG", gong, hsos, args.latitude_limit, args.max_roll))

    candidates: dict[tuple[bool, int, int], list[float]] = {}
    for row in rows:
        key = (row["flip_longitude"], row["polarity"], row["roll_block_pixels"])
        candidates.setdefault(key, []).append(row["pearson_r"])
    recommended_key = max(candidates, key=lambda key: float(np.mean(candidates[key])))
    flip_longitude, polarity, roll_block_pixels = recommended_key
    corrected_hsos = transformed(hsos, flip_longitude, polarity, roll_block_pixels)

    summary = {
        "inputs": {"hmi": str(Path(args.hmi)), "gong": str(Path(args.gong)), "hsos": str(Path(args.hsos))},
        "diagnostic_configuration": {
            "gaussian_sigma_level1_pixels": float(args.sigma),
            "block_size_level1_pixels": int(args.block),
            "latitude_limit_deg": float(args.latitude_limit),
            "max_roll_block_pixels": int(args.max_roll),
        },
        "recommended": {
            "flip_longitude": bool(flip_longitude),
            "polarity": int(polarity),
            "roll_block_pixels": int(roll_block_pixels),
            "roll_level1_pixels": int(roll_block_pixels * args.block),
            "roll_degrees": float(roll_block_pixels * args.block * 360.0 / (hmi.shape[1] * args.block)),
        },
        "hmi_gong_baseline": metrics(hmi, gong, args.latitude_limit),
        "hmi_hsos_original": metrics(hmi, hsos, args.latitude_limit),
        "gong_hsos_original": metrics(gong, hsos, args.latitude_limit),
        "hmi_hsos_recommended": metrics(hmi, corrected_hsos, args.latitude_limit),
        "gong_hsos_recommended": metrics(gong, corrected_hsos, args.latitude_limit),
        "interpretation": (
            "The selected transform maximizes the mean HMI/HSOS and GONG/HSOS Pearson correlation. "
            "It is a coordinate-convention diagnostic and does not modify the input Level 1 FITS files."
        ),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "hsos_orientation_candidates.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path = out_dir / "hsos_orientation_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_diagnostics(
        out_dir / "hsos_orientation_comparison.png",
        hmi,
        gong,
        hsos,
        corrected_hsos,
        args.latitude_limit,
        summary,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hmi", required=True)
    parser.add_argument("--gong", required=True)
    parser.add_argument("--hsos", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--block", type=int, default=4)
    parser.add_argument("--latitude-limit", type=float, default=60.0)
    parser.add_argument("--max-roll", type=int, default=2)
    return parser


def main() -> None:
    summary = run(build_parser().parse_args())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
