"""Level 4 PFSS quality, topology, cross-calibration, and residual diagnostics."""

from __future__ import annotations

import csv
import itertools
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy import odr
from scipy.stats import spearmanr

from .common import product_stem, sha256_file, write_json
from .level2 import Level2Product
from .level3 import Level3Product
from .neutral_lines import DEFAULT_RADII_RSUN, NeutralLineProduct, write_neutral_line_product


@dataclass
class DiagnosticSource:
    source: str
    cr: int
    level1_path: Path
    level1_header: fits.Header
    level1_data: np.ndarray
    valid_mask: np.ndarray
    level2: Level2Product
    level3: Level3Product


@dataclass
class Level4Product:
    radial_profile_csv: Path
    quicklook_png: Path
    qc_path: Path
    neutral_lines: NeutralLineProduct
    qc: dict

    def paths(self) -> list[Path]:
        return [self.radial_profile_csv, self.quicklook_png, self.qc_path, *self.neutral_lines.paths()]


@dataclass
class CrossSourceProduct:
    metrics_csv: Path
    summary_json: Path
    summary_png: Path
    extra_paths: list[Path]

    def paths(self) -> list[Path]:
        return [self.metrics_csv, self.summary_json, self.summary_png, *self.extra_paths]


def _map_edges(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    nlat, nlon = shape
    longitude = np.linspace(0.0, 360.0, nlon + 1)
    sin_latitude = np.linspace(-1.0, 1.0, nlat + 1)
    latitude = np.rad2deg(np.arcsin(np.clip(sin_latitude, -1.0, 1.0)))
    return longitude, latitude


def _robust_limit(data: np.ndarray, percentile: float = 99.0, fallback: float = 1.0) -> float:
    values = np.asarray(data, dtype=np.float64)
    finite = np.abs(values[np.isfinite(values)])
    if finite.size == 0:
        return fallback
    limit = float(np.percentile(finite, percentile))
    return limit if np.isfinite(limit) and limit > 0.0 else fallback


def _draw_map(axis, data: np.ndarray, title: str, cmap: str, limit: float, colorbar_label: str = "Br (G)"):
    longitude, latitude = _map_edges(data.shape)
    image = axis.pcolormesh(
        longitude,
        latitude,
        data,
        shading="flat",
        cmap=cmap,
        vmin=-limit,
        vmax=limit,
        rasterized=True,
    )
    axis.set_xlim(0.0, 360.0)
    axis.set_ylim(-90.0, 90.0)
    axis.set_xlabel("Carrington longitude (deg)")
    axis.set_ylabel("Latitude (deg)")
    axis.set_title(title)
    plt.colorbar(image, ax=axis, label=colorbar_label, fraction=0.035, pad=0.02)
    return image


def _write_radial_profile(path: Path, profile: dict[str, np.ndarray]) -> None:
    names = list(profile)
    rows = zip(*(np.asarray(profile[name]).tolist() for name in names))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        writer.writerows(rows)


def _plot_single_source(path: Path, diagnostic: DiagnosticSource) -> None:
    level1_limit = _robust_limit(diagnostic.level1_data)
    source_surface_limit = _robust_limit(diagnostic.level2.source_surface_br)
    profile = diagnostic.level2.radial_profile
    counts = diagnostic.level3.qc["line_class_counts"]

    figure, axes = plt.subplots(2, 2, figsize=(14, 8.5), constrained_layout=True)
    _draw_map(
        axes[0, 0],
        diagnostic.level1_data,
        f"CR{diagnostic.cr} {diagnostic.source} Level 1 photosphere",
        "RdBu_r",
        level1_limit,
    )
    _draw_map(
        axes[0, 1],
        diagnostic.level2.source_surface_br,
        f"PFSS source surface at {diagnostic.level2.qc['rss_rsun']:.2f} Rsun",
        "RdBu_r",
        source_surface_limit,
    )

    radius = profile["radius_rsun"]
    axes[1, 0].plot(radius, profile["unsigned_flux_g_sr_rsun2"], label="Unsigned flux", lw=2)
    axes[1, 0].plot(radius, np.abs(profile["signed_flux_g_sr_rsun2"]), label="|Signed flux|", lw=1.5)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xlabel("Radius (Rsun)")
    axes[1, 0].set_ylabel("Flux proxy (G sr Rsun^2)")
    axes[1, 0].set_title("Radial magnetic-flux diagnostics")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend()

    labels = ("Closed", "Open +", "Open -", "Ambiguous")
    values = (counts["closed"], counts["open_positive"], counts["open_negative"], counts["ambiguous"])
    axes[1, 1].bar(labels, values, color=("0.6", "#c62828", "#1565c0", "#8e8e8e"))
    axes[1, 1].set_ylabel("Exported field-line count")
    axes[1, 1].set_title("Level 3 topology classes")
    axes[1, 1].grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)


def write_level4_product(diagnostic: DiagnosticSource, output_dir: str | Path,
                         neutral_line_radii_rsun: tuple[float, ...] = DEFAULT_RADII_RSUN,
                         neutral_line_sigma_cells: float = 1.0,
                         neutral_line_minimum_points: int = 4,
                         neutral_line_minimum_length_deg: float = 1.0) -> Level4Product:
    started = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = product_stem(diagnostic.cr, diagnostic.source)
    radial_profile_csv = out_dir / f"{stem}_level4_radial_flux_profile.csv"
    quicklook_png = out_dir / f"{stem}_level4_pfss_diagnostics.png"
    qc_path = out_dir / f"{stem}_level4_qc.json"
    _write_radial_profile(radial_profile_csv, diagnostic.level2.radial_profile)
    _plot_single_source(quicklook_png, diagnostic)
    neutral_lines = write_neutral_line_product(
        diagnostic.level2,
        diagnostic.level1_data,
        diagnostic.valid_mask,
        diagnostic.level1_header,
        diagnostic.source,
        diagnostic.cr,
        out_dir,
        radii_rsun=neutral_line_radii_rsun,
        sigma_cells=neutral_line_sigma_cells,
        minimum_points=neutral_line_minimum_points,
        minimum_length_deg=neutral_line_minimum_length_deg,
    )

    btheta = diagnostic.level2.btheta_face.to_value()
    bphi = diagnostic.level2.bphi_face.to_value()
    outer_tangential_rms = float(
        np.sqrt((np.mean(btheta[:, :, -1] ** 2) + np.mean(bphi[:, :, -1] ** 2)) / 2.0)
    )
    source_surface_rms = float(np.sqrt(np.mean(diagnostic.level2.source_surface_br.astype(np.float64) ** 2)))
    counts = diagnostic.level3.qc["line_class_counts"]
    exported = max(int(diagnostic.level3.qc["exported_line_count"]), 1)
    qc = {
        "product_level": 4,
        "source": diagnostic.source,
        "carrington_rotation": int(diagnostic.cr),
        "input_level1_file": diagnostic.level1_path.name,
        "input_level1_sha256": sha256_file(diagnostic.level1_path),
        "valid_level1_fraction": float(np.mean(diagnostic.valid_mask)),
        "level2_boundary_reproduction_rmse_g": diagnostic.level2.qc["boundary_reproduction_rmse_g"],
        "level2_boundary_reproduction_max_abs_g": diagnostic.level2.qc["boundary_reproduction_max_abs_g"],
        "max_abs_signed_flux_g_sr_rsun2": diagnostic.level2.qc["max_abs_signed_flux_g_sr_rsun2"],
        "photosphere_unsigned_flux_g_sr_rsun2": diagnostic.level2.qc["photosphere_unsigned_flux_g_sr_rsun2"],
        "source_surface_unsigned_flux_g_sr_rsun2": diagnostic.level2.qc["source_surface_unsigned_flux_g_sr_rsun2"],
        "outermost_cell_center_tangential_rms_g": outer_tangential_rms,
        "source_surface_radial_rms_g": source_surface_rms,
        "outer_tangential_to_source_surface_radial_rms_ratio": (
            outer_tangential_rms / source_surface_rms if source_surface_rms > 0 else None
        ),
        "line_class_counts": counts,
        "line_class_fractions": {name: int(value) / exported for name, value in counts.items()},
        "trace_export_fraction": diagnostic.level3.qc["trace_export_fraction"],
        "unexported_or_degenerate_line_count": diagnostic.level3.qc["unexported_or_degenerate_line_count"],
        "trace_quality_warning": diagnostic.level3.qc["trace_quality_warning"],
        "radial_profile_csv": radial_profile_csv.name,
        "radial_profile_csv_sha256": sha256_file(radial_profile_csv),
        "quicklook_png": quicklook_png.name,
        "quicklook_png_sha256": sha256_file(quicklook_png),
        "neutral_line_fields_fits": neutral_lines.fields_fits.name,
        "neutral_line_coordinates_csv": neutral_lines.coordinates_csv.name,
        "neutral_line_quicklook_png": neutral_lines.quicklook_png.name,
        "neutral_line_qc_json": neutral_lines.qc_path.name,
        "neutral_line_radii_rsun": list(neutral_line_radii_rsun),
        "neutral_line_sigma_cells": float(neutral_line_sigma_cells),
        "notes": {
            "signed_flux": "Includes r^2 and should remain close to zero for a flux-balanced PFSS solution.",
            "outer_tangential": "Sampled at the outermost tangential-component cell center, not exactly on the source-surface face.",
            "current_sheet": "PFSS is current-free. The source-surface Br=0 line is only a proxy for the HCS base.",
        },
        "write_seconds": float(time.perf_counter() - started),
    }
    write_json(qc_path, qc)
    return Level4Product(
        radial_profile_csv=radial_profile_csv,
        quicklook_png=quicklook_png,
        qc_path=qc_path,
        neutral_lines=neutral_lines,
        qc=qc,
    )


def _finite_pair(first: np.ndarray, second: np.ndarray, mask: np.ndarray | None = None):
    valid = np.isfinite(first) & np.isfinite(second)
    if mask is not None:
        valid &= mask
    return first[valid].astype(np.float64), second[valid].astype(np.float64), valid


def pair_metrics(first: np.ndarray, second: np.ndarray, mask: np.ndarray | None = None) -> dict:
    x, y, _ = _finite_pair(first, second, mask)
    if x.size < 3:
        raise ValueError("At least three common valid cells are needed for pair metrics")
    difference = y - x
    pearson = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else None
    spearman = float(spearmanr(x, y).statistic) if np.std(x) > 0 and np.std(y) > 0 else None
    return {
        "n": int(x.size),
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "bias_second_minus_first_g": float(np.mean(difference)),
        "mae_g": float(np.mean(np.abs(difference))),
        "rmse_g": float(np.sqrt(np.mean(difference**2))),
    }


def _block_average(data: np.ndarray, valid: np.ndarray, block_lat: int, block_lon: int,
                   minimum_valid_fraction: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    nlat = (data.shape[0] // block_lat) * block_lat
    nlon = (data.shape[1] // block_lon) * block_lon
    values = np.asarray(data[:nlat, :nlon], dtype=np.float64)
    mask = np.asarray(valid[:nlat, :nlon], dtype=bool) & np.isfinite(values)
    values_4d = values.reshape(nlat // block_lat, block_lat, nlon // block_lon, block_lon)
    mask_4d = mask.reshape(nlat // block_lat, block_lat, nlon // block_lon, block_lon)
    count = np.sum(mask_4d, axis=(1, 3))
    total = block_lat * block_lon
    summed = np.sum(np.where(mask_4d, values_4d, 0.0), axis=(1, 3))
    output = np.full(count.shape, np.nan, dtype=np.float64)
    enough = count >= minimum_valid_fraction * total
    np.divide(summed, count, out=output, where=enough)
    return output, enough


def _odr_fit(source: np.ndarray, hmi: np.ndarray, max_points: int, random_seed: int) -> dict:
    if source.size < 20:
        raise ValueError("At least 20 area-averaged cells are required for ODR")
    if source.size > max_points:
        rng = np.random.default_rng(int(random_seed))
        index = rng.choice(source.size, size=int(max_points), replace=False)
        x_fit = source[index]
        y_fit = hmi[index]
    else:
        x_fit = source
        y_fit = hmi
    initial_slope, initial_intercept = np.polyfit(x_fit, y_fit, 1)

    def linear(beta, x):
        return beta[0] + beta[1] * x

    result = odr.ODR(
        odr.Data(x_fit, y_fit),
        odr.Model(linear),
        beta0=[float(initial_intercept), float(initial_slope)],
        maxit=200,
    ).run()
    intercept, slope = result.beta
    intercept_sd, slope_sd = result.sd_beta
    residual = hmi - (intercept + slope * source)
    return {
        "intercept_g": float(intercept),
        "slope": float(slope),
        "intercept_sd_g": float(intercept_sd),
        "slope_sd": float(slope_sd),
        "n_odr": int(x_fit.size),
        "fit_rmse_g": float(np.sqrt(np.mean(residual**2))),
        "fit_mae_g": float(np.mean(np.abs(residual))),
        "fit_pearson_r": float(np.corrcoef(source, hmi)[0, 1]),
    }


def _calibration_samples(hmi: DiagnosticSource, source: DiagnosticSource, block_lat: int, block_lon: int,
                         clip_g: float, latitude_limit_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    common_mask = hmi.valid_mask & source.valid_mask
    hmi_block, hmi_valid = _block_average(hmi.level1_data, common_mask, block_lat, block_lon)
    source_block, source_valid = _block_average(source.level1_data, common_mask, block_lat, block_lon)
    valid = hmi_valid & source_valid & np.isfinite(hmi_block) & np.isfinite(source_block)
    nlat_block = hmi_block.shape[0]
    sin_edges = np.linspace(-1.0, 1.0, nlat_block + 1)
    latitude = np.rad2deg(np.arcsin(np.clip(0.5 * (sin_edges[:-1] + sin_edges[1:]), -1.0, 1.0)))
    valid &= (np.abs(latitude) <= float(latitude_limit_deg))[:, None]
    if clip_g > 0.0:
        valid &= (np.abs(hmi_block) <= clip_g) & (np.abs(source_block) <= clip_g)
    return source_block[valid], hmi_block[valid], valid


def _diagnostic_header(source: DiagnosticSource, content: str, hmi: DiagnosticSource, odr_result: dict) -> fits.Header:
    header = source.level1_header.copy()
    header["CONTENT"] = content
    header["PRODLEV"] = (4, "Data product level")
    header["REFSRC"] = ("HMI", "Cross-calibration reference")
    header["ODR_A"] = (odr_result["intercept_g"], "HMI = a + b * source; a [G]")
    header["ODR_B"] = (odr_result["slope"], "HMI = a + b * source")
    header["ODR_R"] = (odr_result["fit_pearson_r"], "Pearson r of selected area averages")
    header["ODR_RMS"] = (odr_result["fit_rmse_g"], "Selected-area residual RMS [G]")
    header["SRCFILE"] = source.level1_path.name
    header["REFFILE"] = hmi.level1_path.name
    header.add_history("Level 4 ODR calibration was fit on common-grid area averages without auto-alignment.")
    return header


def _plot_calibration(path: Path, hmi: DiagnosticSource, source: DiagnosticSource, calibrated: np.ndarray,
                      residual: np.ndarray, source_samples: np.ndarray, hmi_samples: np.ndarray,
                      odr_result: dict) -> None:
    value_limit = max(_robust_limit(hmi.level1_data), _robust_limit(source.level1_data))
    residual_limit = _robust_limit(residual)
    figure, axes = plt.subplots(2, 2, figsize=(14, 8.5), constrained_layout=True)
    _draw_map(axes[0, 0], source.level1_data, f"{source.source} Level 1", "RdBu_r", value_limit)
    _draw_map(axes[0, 1], hmi.level1_data, "HMI Level 1 reference", "RdBu_r", value_limit)
    _draw_map(axes[1, 0], residual, "HMI - ODR-calibrated source", "coolwarm", residual_limit, "Residual (G)")

    hexbin = axes[1, 1].hexbin(source_samples, hmi_samples, gridsize=100, bins="log", mincnt=1)
    sample_min = float(min(np.min(source_samples), np.min(hmi_samples)))
    sample_max = float(max(np.max(source_samples), np.max(hmi_samples)))
    x_line = np.linspace(sample_min, sample_max, 200)
    axes[1, 1].plot(x_line, x_line, "k--", lw=1.2, label="1:1")
    axes[1, 1].plot(
        x_line,
        odr_result["intercept_g"] + odr_result["slope"] * x_line,
        color="#d32f2f",
        lw=2,
        label="ODR",
    )
    axes[1, 1].set_xlabel(f"{source.source} area-averaged Br (G)")
    axes[1, 1].set_ylabel("HMI area-averaged Br (G)")
    axes[1, 1].set_title(
        f"HMI = {odr_result['intercept_g']:.3g} + {odr_result['slope']:.3g} x; "
        f"r={odr_result['fit_pearson_r']:.3f}"
    )
    axes[1, 1].legend()
    plt.colorbar(hexbin, ax=axes[1, 1], label="log count", fraction=0.035, pad=0.02)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _metrics_matrix(metrics: list[dict], sources: list[str], domain: str, field: str) -> np.ndarray:
    matrix = np.full((len(sources), len(sources)), np.nan, dtype=np.float64)
    np.fill_diagonal(matrix, 1.0 if field == "pearson_r" else 0.0)
    source_index = {name: index for index, name in enumerate(sources)}
    for row in metrics:
        if row["domain"] != domain:
            continue
        i = source_index[row["first_source"]]
        j = source_index[row["second_source"]]
        value = row[field]
        if value is not None:
            matrix[i, j] = matrix[j, i] = value
    return matrix


def _plot_metric_summary(path: Path, metrics: list[dict], sources: list[str]) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10, 8.5), constrained_layout=True)
    specifications = (
        ("photosphere", "pearson_r", "Photosphere Pearson r", "coolwarm", -1.0, 1.0),
        ("photosphere", "rmse_g", "Photosphere RMSE (G)", "viridis", 0.0, None),
        ("source_surface", "pearson_r", "Source-surface Pearson r", "coolwarm", -1.0, 1.0),
        ("source_surface", "rmse_g", "Source-surface RMSE (G)", "viridis", 0.0, None),
    )
    for axis, (domain, field, title, cmap, vmin, vmax) in zip(axes.ravel(), specifications):
        matrix = _metrics_matrix(metrics, sources, domain, field)
        image = axis.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_xticks(np.arange(len(sources)), labels=sources)
        axis.set_yticks(np.arange(len(sources)), labels=sources)
        axis.set_title(title)
        for row in range(len(sources)):
            for column in range(len(sources)):
                if np.isfinite(matrix[row, column]):
                    axis.text(column, row, f"{matrix[row, column]:.3g}", ha="center", va="center", color="black")
        plt.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)


def write_cross_source_products(diagnostics: list[DiagnosticSource], output_dir: str | Path,
                                block_lat: int = 2, block_lon: int = 2, clip_g: float = 25.0,
                                latitude_limit_deg: float = 60.0, max_odr_points: int = 100000,
                                random_seed: int = 2026) -> CrossSourceProduct | None:
    if len(diagnostics) < 2:
        return None
    cr_values = {item.cr for item in diagnostics}
    shapes = {item.level1_data.shape for item in diagnostics}
    if len(cr_values) != 1:
        raise ValueError(f"Cross-source Level 4 requires one Carrington rotation, got {sorted(cr_values)}")
    if len(shapes) != 1:
        raise ValueError(f"Cross-source Level 4 requires one common Level 1 grid, got {sorted(shapes)}")

    cr = diagnostics[0].cr
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = out_dir / f"CR{cr:04d}_level4_pairwise_metrics.csv"
    summary_json = out_dir / f"CR{cr:04d}_level4_cross_source_summary.json"
    summary_png = out_dir / f"CR{cr:04d}_level4_pairwise_summary.png"
    extra_paths: list[Path] = []
    metrics: list[dict] = []

    for first, second in itertools.combinations(diagnostics, 2):
        common_mask = first.valid_mask & second.valid_mask
        photosphere = pair_metrics(first.level1_data, second.level1_data, common_mask)
        photosphere.update({"domain": "photosphere", "first_source": first.source, "second_source": second.source})
        metrics.append(photosphere)
        source_surface = pair_metrics(first.level2.source_surface_br, second.level2.source_surface_br)
        source_surface.update(
            {"domain": "source_surface", "first_source": first.source, "second_source": second.source}
        )
        metrics.append(source_surface)

    hmi = next((item for item in diagnostics if item.source.upper() == "HMI"), None)
    calibrations: list[dict] = []
    if hmi is not None:
        for source in diagnostics:
            if source is hmi:
                continue
            source_samples, hmi_samples, _ = _calibration_samples(
                hmi, source, int(block_lat), int(block_lon), float(clip_g), float(latitude_limit_deg)
            )
            result = _odr_fit(source_samples, hmi_samples, int(max_odr_points), int(random_seed))
            result.update(
                {
                    "source": source.source,
                    "reference": "HMI",
                    "block_shape_level1_cells": [int(block_lat), int(block_lon)],
                    "clip_g": float(clip_g),
                    "latitude_limit_deg": float(latitude_limit_deg),
                    "common_grid_auto_alignment_applied": False,
                }
            )
            calibrated = result["intercept_g"] + result["slope"] * source.level1_data
            common_mask = hmi.valid_mask & source.valid_mask
            residual = np.where(common_mask, hmi.level1_data - calibrated, np.nan)
            calibrated_path = out_dir / f"CR{cr:04d}_{source.source}_level4_odr_to_HMI.fits"
            residual_path = out_dir / f"CR{cr:04d}_{source.source}_level4_HMI_minus_odr_residual.fits"
            plot_path = out_dir / f"CR{cr:04d}_{source.source}_level4_odr_diagnostics.png"
            header = _diagnostic_header(source, "Level 4 ODR-calibrated radial field on HMI scale", hmi, result)
            fits.PrimaryHDU(data=calibrated.astype(np.float32), header=header).writeto(
                calibrated_path, overwrite=True, checksum=True
            )
            residual_header = header.copy()
            residual_header["CONTENT"] = "Level 4 residual: HMI minus ODR-calibrated source"
            fits.PrimaryHDU(data=residual.astype(np.float32), header=residual_header).writeto(
                residual_path, overwrite=True, checksum=True
            )
            _plot_calibration(plot_path, hmi, source, calibrated, residual, source_samples, hmi_samples, result)
            result["calibrated_fits"] = calibrated_path.name
            result["calibrated_fits_sha256"] = sha256_file(calibrated_path)
            result["residual_fits"] = residual_path.name
            result["residual_fits_sha256"] = sha256_file(residual_path)
            result["diagnostic_png"] = plot_path.name
            result["diagnostic_png_sha256"] = sha256_file(plot_path)
            calibrations.append(result)
            extra_paths.extend((calibrated_path, residual_path, plot_path))

    fieldnames = (
        "domain",
        "first_source",
        "second_source",
        "n",
        "pearson_r",
        "spearman_rho",
        "bias_second_minus_first_g",
        "mae_g",
        "rmse_g",
    )
    with open(metrics_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)
    source_names = [item.source for item in diagnostics]
    _plot_metric_summary(summary_png, metrics, source_names)
    summary = {
        "product_level": 4,
        "carrington_rotation": int(cr),
        "sources": source_names,
        "common_grid_shape": list(diagnostics[0].level1_data.shape),
        "pairwise_metrics": metrics,
        "odr_calibrations_to_hmi": calibrations,
        "metrics_csv": metrics_csv.name,
        "metrics_csv_sha256": sha256_file(metrics_csv),
        "summary_png": summary_png.name,
        "summary_png_sha256": sha256_file(summary_png),
        "interpretation_note": (
            "Equal PNG canvas sizes are not used as evidence of alignment. All comparisons use common Level 1 FITS "
            "cells and validity masks; ODR uses area-averaged cells and performs no hidden flip or roll."
        ),
    }
    write_json(summary_json, summary)
    return CrossSourceProduct(
        metrics_csv=metrics_csv,
        summary_json=summary_json,
        summary_png=summary_png,
        extra_paths=extra_paths,
    )
