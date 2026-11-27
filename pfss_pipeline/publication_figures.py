"""Build publication figures from standardized Level 1 magnetograms."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy import odr


SOURCE_ORDER = ("HMI", "GONG", "HSOS")


@dataclass
class Level1Map:
    cr: int
    source: str
    path: Path
    data: np.ndarray
    valid: np.ndarray
    header: fits.Header


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_level1(cr: int, source: str, path: str | Path) -> Level1Map:
    level1_path = Path(path).resolve()
    with fits.open(level1_path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float64).copy()
        header = hdul[0].header.copy()
    if data.ndim != 2:
        raise ValueError(f"Level 1 FITS must be 2D: {level1_path}")
    header_cr = int(header.get("CAR_ROT", cr))
    header_source = str(header.get("SRCNAME", source)).upper()
    if header_cr != int(cr):
        raise ValueError(f"CR mismatch for {level1_path}: expected {cr}, got {header_cr}")
    if header_source != source.upper():
        raise ValueError(f"Source mismatch for {level1_path}: expected {source}, got {header_source}")

    mask_path = level1_path.with_name(f"{level1_path.stem}_valid_mask.fits")
    if mask_path.exists():
        with fits.open(mask_path, memmap=False) as hdul:
            valid = np.asarray(hdul[0].data, dtype=bool).copy()
    else:
        valid = np.isfinite(data)
    if valid.shape != data.shape:
        raise ValueError(f"Validity-mask shape mismatch for {level1_path}")
    valid &= np.isfinite(data)
    return Level1Map(
        cr=int(cr),
        source=source.upper(),
        path=level1_path,
        data=data,
        valid=valid,
        header=header,
    )


def map_edges(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    nlat, nlon = shape
    longitude = np.linspace(0.0, 360.0, nlon + 1)
    sin_latitude = np.linspace(-1.0, 1.0, nlat + 1)
    latitude = np.rad2deg(np.arcsin(np.clip(sin_latitude, -1.0, 1.0)))
    return longitude, latitude


def draw_map(axis, data: np.ndarray, title: str, limit: float, cmap: str = "RdBu_r"):
    longitude, latitude = map_edges(data.shape)
    image = axis.pcolormesh(
        longitude,
        latitude,
        data,
        shading="flat",
        cmap=cmap,
        vmin=-float(limit),
        vmax=float(limit),
        rasterized=True,
    )
    axis.set_xlim(0.0, 360.0)
    axis.set_ylim(-90.0, 90.0)
    axis.set_xticks(np.arange(0.0, 361.0, 60.0))
    axis.set_yticks(np.arange(-90.0, 91.0, 30.0))
    axis.set_title(title, fontsize=10)
    return image


def block_average(
    data: np.ndarray,
    valid: np.ndarray,
    block_lat: int,
    block_lon: int,
    minimum_valid_fraction: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    nlat = (data.shape[0] // block_lat) * block_lat
    nlon = (data.shape[1] // block_lon) * block_lon
    values = np.asarray(data[:nlat, :nlon], dtype=np.float64)
    mask = np.asarray(valid[:nlat, :nlon], dtype=bool) & np.isfinite(values)
    values = values.reshape(nlat // block_lat, block_lat, nlon // block_lon, block_lon)
    mask = mask.reshape(nlat // block_lat, block_lat, nlon // block_lon, block_lon)
    count = np.sum(mask, axis=(1, 3))
    summed = np.sum(np.where(mask, values, 0.0), axis=(1, 3))
    output = np.full(count.shape, np.nan, dtype=np.float64)
    enough = count >= minimum_valid_fraction * block_lat * block_lon
    np.divide(summed, count, out=output, where=enough)
    return output, enough


def calibration_samples(
    hmi: Level1Map,
    source: Level1Map,
    block_lat: int,
    block_lon: int,
    clip_g: float,
    latitude_limit_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    common = hmi.valid & source.valid
    hmi_block, hmi_valid = block_average(hmi.data, common, block_lat, block_lon)
    source_block, source_valid = block_average(source.data, common, block_lat, block_lon)
    valid = hmi_valid & source_valid & np.isfinite(hmi_block) & np.isfinite(source_block)
    nlat = hmi_block.shape[0]
    sin_edges = np.linspace(-1.0, 1.0, nlat + 1)
    latitude = np.rad2deg(np.arcsin(np.clip(0.5 * (sin_edges[:-1] + sin_edges[1:]), -1.0, 1.0)))
    valid &= (np.abs(latitude) <= float(latitude_limit_deg))[:, None]
    if clip_g > 0.0:
        valid &= (np.abs(hmi_block) <= clip_g) & (np.abs(source_block) <= clip_g)
    return source_block[valid], hmi_block[valid]


def fit_odr(source: np.ndarray, hmi: np.ndarray) -> dict[str, float | int]:
    if source.size < 20:
        raise ValueError("At least 20 area-averaged cells are required for ODR")

    def linear(beta, x):
        return beta[0] + beta[1] * x

    initial_slope, initial_intercept = np.polyfit(source, hmi, 1)
    result = odr.ODR(
        odr.Data(source, hmi),
        odr.Model(linear),
        beta0=[float(initial_intercept), float(initial_slope)],
        maxit=200,
    ).run()
    intercept, slope = result.beta
    intercept_sd, slope_sd = result.sd_beta
    fitted = intercept + slope * source
    residual = hmi - fitted
    return {
        "intercept_g": float(intercept),
        "slope": float(slope),
        "intercept_sd_g": float(intercept_sd),
        "slope_sd": float(slope_sd),
        "n": int(source.size),
        "pearson_r": float(np.corrcoef(source, hmi)[0, 1]),
        "rmse_g": float(np.sqrt(np.mean(residual**2))),
        "mae_g": float(np.mean(np.abs(residual))),
    }


def build_level1_figure(
    rotations: list[int],
    maps: dict[tuple[int, str], Level1Map],
    path: Path,
    vabs: float,
) -> None:
    figure, axes = plt.subplots(
        len(rotations),
        len(SOURCE_ORDER),
        figsize=(14.5, 6.7),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)
    image = None
    for row, cr in enumerate(rotations):
        for column, source in enumerate(SOURCE_ORDER):
            axis = axes[row, column]
            item = maps[(cr, source)]
            image = draw_map(axis, item.data, source, vabs)
            if row == len(rotations) - 1:
                axis.set_xlabel("Carrington longitude (deg)")
            if column == 0:
                axis.set_ylabel(f"CR{cr}\nLatitude (deg)")
    if image is not None:
        figure.colorbar(image, ax=axes.ravel().tolist(), label=r"$B_r$ (G)", fraction=0.018, pad=0.01)
    figure.suptitle("Standardized photospheric boundary maps", fontsize=14)
    figure.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.08)
    plt.close(figure)


def build_odr_scatter_figure(
    rotations: list[int],
    maps: dict[tuple[int, str], Level1Map],
    results: dict[tuple[int, str], dict],
    path: Path,
    axis_vabs: float,
) -> None:
    limit = float(axis_vabs)
    if limit <= 0.0:
        pooled = np.concatenate(
            [
                np.abs(results[(cr, name)][key])
                for cr in rotations
                for name in ("GONG", "HSOS")
                for key in ("source_samples", "hmi_samples")
            ]
        )
        limit = float(np.nanpercentile(pooled, 99.0))
        if not np.isfinite(limit) or limit <= 0.0:
            limit = 1.0
    figure, axes = plt.subplots(
        len(rotations),
        2,
        figsize=(10.5, 8.8),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)
    last_hexbin = None
    for row, cr in enumerate(rotations):
        for column, source_name in enumerate(("GONG", "HSOS")):
            axis = axes[row, column]
            result = results[(cr, source_name)]
            source = result["source_samples"]
            hmi = result["hmi_samples"]
            metrics = result["metrics"]
            last_hexbin = axis.hexbin(
                source,
                hmi,
                gridsize=75,
                bins="log",
                mincnt=1,
                cmap="viridis",
                extent=(-limit, limit, -limit, limit),
            )
            line = np.linspace(-limit, limit, 200)
            axis.plot(line, line, color="0.25", ls="--", lw=1.1, label="1:1")
            axis.plot(
                line,
                metrics["intercept_g"] + metrics["slope"] * line,
                color="#d62728",
                lw=1.8,
                label="ODR",
            )
            axis.set_xlim(-limit, limit)
            axis.set_ylim(-limit, limit)
            axis.set_aspect("equal", adjustable="box")
            axis.grid(alpha=0.18)
            axis.set_title(
                f"CR{cr}: {source_name} to HMI\n"
                f"a={metrics['intercept_g']:.2f} G, b={metrics['slope']:.3f}, "
                f"r={metrics['pearson_r']:.3f}",
                fontsize=10,
            )
            if row == len(rotations) - 1:
                axis.set_xlabel(f"{source_name} area-averaged $B_r$ (G)")
            if column == 0:
                axis.set_ylabel("HMI area-averaged $B_r$ (G)")
            axis.legend(loc="upper left", fontsize=8)
    if last_hexbin is not None:
        figure.colorbar(last_hexbin, ax=axes.ravel().tolist(), label="log count", fraction=0.025, pad=0.02)
    figure.suptitle("Cross-instrument ODR comparison on the common Level 1 grid", fontsize=14)
    figure.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.08)
    plt.close(figure)


def build_odr_residual_figure(
    rotations: list[int],
    results: dict[tuple[int, str], dict],
    path: Path,
    residual_vabs: float,
) -> None:
    figure, axes = plt.subplots(
        len(rotations),
        2,
        figsize=(13.5, 6.8),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)
    residual_image = None
    for row, cr in enumerate(rotations):
        for column, source_name in enumerate(("GONG", "HSOS")):
            axis = axes[row, column]
            result = results[(cr, source_name)]
            residual_image = draw_map(
                axis,
                result["residual"],
                f"{source_name} to HMI",
                residual_vabs,
                cmap="coolwarm",
            )
            if column == 0:
                axis.set_ylabel(f"CR{cr}\nLatitude (deg)")
            if row == len(rotations) - 1:
                axis.set_xlabel("Carrington longitude (deg)")
    if residual_image is not None:
        figure.colorbar(
            residual_image,
            ax=axes.ravel().tolist(),
            label="Residual (G)",
            fraction=0.018,
            pad=0.012,
        )
    figure.suptitle(r"Spatial residuals: HMI $-$ ODR-calibrated source", fontsize=14)
    figure.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.08)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rotation",
        nargs=4,
        action="append",
        required=True,
        metavar=("CR", "HMI_FITS", "GONG_FITS", "HSOS_FITS"),
        help="One rotation and its HMI, GONG, and HSOS Level 1 FITS paths. Repeat for each row.",
    )
    parser.add_argument("--out", required=True, help="Publication-figure output directory.")
    parser.add_argument("--vabs", type=float, default=25.0, help="Shared Level 1 and calibrated-map color limit.")
    parser.add_argument("--residual-vabs", type=float, default=25.0, help="Shared residual-map color limit.")
    parser.add_argument(
        "--block-lat",
        type=int,
        default=2,
        help=(
            "ODR block height in Level 1 cells. The default 2 reduces the 360x720 Level 1 grid "
            "to the same 180x360 block grid as 8x10 blocks on a 1440x3600 comparison grid."
        ),
    )
    parser.add_argument(
        "--block-lon",
        type=int,
        default=2,
        help="ODR block width in Level 1 cells. See --block-lat.",
    )
    parser.add_argument(
        "--clip-g",
        type=float,
        default=0.0,
        help=(
            "Discard blocks whose |Br| exceeds this value in either source; <=0 applies no "
            "field-strength cut, which is the published configuration."
        ),
    )
    parser.add_argument(
        "--latitude-limit",
        type=float,
        default=60.0,
        help="Keep blocks whose centre latitude satisfies |lat| <= this value.",
    )
    parser.add_argument(
        "--odr-axis-vabs",
        type=float,
        default=25.0,
        help=(
            "Half-range of the ODR scatter axes in gauss. Display only; it does not select "
            "fit samples. Use <=0 to scale the axes from the 99th percentile of the samples."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rotations: list[int] = []
    maps: dict[tuple[int, str], Level1Map] = {}
    for cr_text, hmi_path, gong_path, hsos_path in args.rotation:
        cr = int(cr_text)
        if cr in rotations:
            raise ValueError(f"Duplicate rotation: CR{cr}")
        rotations.append(cr)
        for source, path in zip(SOURCE_ORDER, (hmi_path, gong_path, hsos_path)):
            maps[(cr, source)] = read_level1(cr, source, path)
    shapes = {item.data.shape for item in maps.values()}
    if len(shapes) != 1:
        raise ValueError(f"All Level 1 maps must share one grid shape, got {sorted(shapes)}")

    odr_results: dict[tuple[int, str], dict] = {}
    for cr in rotations:
        hmi = maps[(cr, "HMI")]
        for source_name in ("GONG", "HSOS"):
            source = maps[(cr, source_name)]
            source_samples, hmi_samples = calibration_samples(
                hmi,
                source,
                int(args.block_lat),
                int(args.block_lon),
                float(args.clip_g),
                float(args.latitude_limit),
            )
            metrics = fit_odr(source_samples, hmi_samples)
            calibrated = metrics["intercept_g"] + metrics["slope"] * source.data
            residual = np.where(hmi.valid & source.valid, hmi.data - calibrated, np.nan)
            odr_results[(cr, source_name)] = {
                "source_samples": source_samples,
                "hmi_samples": hmi_samples,
                "metrics": metrics,
                "calibrated": calibrated,
                "residual": residual,
            }

    level1_path = out_dir / "dual_rotation_level1_2x3.png"
    odr_scatter_path = out_dir / "dual_rotation_odr_scatter_2x2.png"
    odr_residual_path = out_dir / "dual_rotation_odr_residuals_2x2.png"
    build_level1_figure(rotations, maps, level1_path, float(args.vabs))
    build_odr_scatter_figure(rotations, maps, odr_results, odr_scatter_path, float(args.odr_axis_vabs))
    build_odr_residual_figure(
        rotations,
        odr_results,
        odr_residual_path,
        float(args.residual_vabs),
    )

    manifest = {
        "rotations": rotations,
        "source_order": list(SOURCE_ORDER),
        "common_grid_shape": list(next(iter(shapes))),
        "level1_maps_are_smoothed": False,
        "level1_color_limit_g": float(args.vabs),
        "odr": {
            "block_shape_level1_cells": [int(args.block_lat), int(args.block_lon)],
            "minimum_block_common_support_fraction": 0.75,
            "clip_g": float(args.clip_g),
            "field_strength_cut_applied": bool(float(args.clip_g) > 0.0),
            "latitude_limit_deg": float(args.latitude_limit),
            "scatter_axis_vabs_g_display_only": float(args.odr_axis_vabs),
            "hidden_flip_or_roll_applied": False,
            "fits": {
                f"CR{cr}_{source}": {
                    "input": str(item.path),
                    "sha256": sha256_file(item.path),
                    "valid_fraction": float(np.mean(item.valid)),
                }
                for (cr, source), item in maps.items()
            },
            "calibrations": {
                f"CR{cr}_{source}_to_HMI": result["metrics"]
                for (cr, source), result in odr_results.items()
            },
        },
        "figures": {
            "level1_2x3": level1_path.name,
            "odr_scatter_2x2": odr_scatter_path.name,
            "odr_residuals_2x2": odr_residual_path.name,
        },
        "hsos_provenance": {
            "CR2144": "Official HSOS synoptic FITS",
            "CR2200": "Synoptic map reconstructed from 135 HSOS full-disk magnetograms",
        },
    }
    manifest_path = out_dir / "dual_rotation_figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for path in (level1_path, odr_scatter_path, odr_residual_path, manifest_path):
        print(path)


if __name__ == "__main__":
    main()
