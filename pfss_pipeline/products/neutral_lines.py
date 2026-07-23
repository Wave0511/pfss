"""Create reproducible PFSS radial-field and neutral-line diagnostics."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter

from .common import product_stem, sha256_file, write_json
from .level2 import Level2Product


DEFAULT_RADII_RSUN = (1.0, 1.25, 1.5, 2.0, 2.5)


@dataclass(frozen=True)
class NeutralLineProduct:
    fields_fits: Path
    coordinates_csv: Path
    quicklook_png: Path
    qc_path: Path
    qc: dict

    def paths(self) -> list[Path]:
        return [self.fields_fits, self.coordinates_csv, self.quicklook_png, self.qc_path]


def _radius_tag(radius: float) -> str:
    return f"R{int(round(float(radius) * 1000.0)):04d}"


def _diagnostic_type(radius: float, rss: float) -> str:
    if np.isclose(radius, 1.0, atol=1e-8):
        return "photospheric_pil"
    if np.isclose(radius, rss, atol=1e-8):
        return "source_surface_neutral_line_hcs_base_proxy"
    return "height_dependent_neutral_line"


def sample_br_at_radius(level2: Level2Product, level1_data: np.ndarray, radius: float) -> tuple[np.ndarray, str]:
    """Sample Br at one radius using the native PFSS log-radius face grid."""
    radius = float(radius)
    radii = np.asarray(level2.radial_profile["radius_rsun"], dtype=np.float64)
    if radius < radii[0] - 1e-10 or radius > radii[-1] + 1e-10:
        raise ValueError(f"Requested radius {radius} is outside PFSS domain [{radii[0]}, {radii[-1]}]")
    if np.isclose(radius, 1.0, atol=1e-8):
        return np.asarray(level1_data, dtype=np.float64).copy(), "Level 1 lower boundary"

    values = np.asarray(level2.br_face.to_value(), dtype=np.float64)
    exact = np.flatnonzero(np.isclose(radii, radius, rtol=0.0, atol=1e-10))
    if exact.size:
        return values[:, :, int(exact[0])].T.copy(), "native PFSS radial face"

    upper = int(np.searchsorted(radii, radius, side="right"))
    lower = upper - 1
    log_radii = np.log(radii)
    weight = (np.log(radius) - log_radii[lower]) / (log_radii[upper] - log_radii[lower])
    sampled = (1.0 - weight) * values[:, :, lower] + weight * values[:, :, upper]
    return sampled.T, "linear interpolation on native log-radius coordinate"


def smooth_for_contours(data: np.ndarray, valid_mask: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Gaussian smooth with periodic longitude and normalized missing-data weights."""
    values = np.asarray(data, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(values)
    if float(sigma_cells) <= 0.0:
        return np.where(valid, values, np.nan)
    sigma = (float(sigma_cells), float(sigma_cells))
    modes = ("nearest", "wrap")
    numerator = gaussian_filter(np.where(valid, values, 0.0), sigma=sigma, mode=modes)
    denominator = gaussian_filter(valid.astype(np.float64), sigma=sigma, mode=modes)
    output = np.full(values.shape, np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=output, where=denominator >= 0.5)
    return output


def _map_coordinates(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    nlat, nlon = shape
    longitude = (np.arange(nlon, dtype=np.float64) + 0.5) * (360.0 / nlon)
    sin_latitude = -1.0 + 2.0 * ((np.arange(nlat, dtype=np.float64) + 0.5) / nlat)
    latitude = np.rad2deg(np.arcsin(np.clip(sin_latitude, -1.0, 1.0)))
    return longitude, latitude


def _spherical_length(longitude_unwrapped: np.ndarray, latitude: np.ndarray, radius: float) -> tuple[float, float]:
    lon = np.deg2rad(np.asarray(longitude_unwrapped, dtype=np.float64))
    lat = np.deg2rad(np.asarray(latitude, dtype=np.float64))
    if lon.size < 2:
        return 0.0, 0.0
    dot = (
        np.sin(lat[:-1]) * np.sin(lat[1:])
        + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.cos(lon[1:] - lon[:-1])
    )
    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    total_radians = float(np.sum(angle))
    return float(np.rad2deg(total_radians)), float(radius * total_radians)


def extract_zero_contours(data: np.ndarray, radius: float, minimum_points: int = 4,
                          minimum_length_deg: float = 1.0) -> list[dict]:
    """Extract seam-aware zero contours from a full-Sun CEA map."""
    values = np.asarray(data, dtype=np.float64)
    longitude, latitude = _map_coordinates(values.shape)
    padded_values = np.concatenate((values[:, -1:], values, values[:, :1]), axis=1)
    padded_longitude = np.concatenate((longitude[-1:] - 360.0, longitude, longitude[:1] + 360.0))

    figure, axis = plt.subplots(figsize=(4, 2))
    try:
        contour = axis.contour(padded_longitude, latitude, padded_values, levels=[0.0])
        raw_segments = contour.allsegs[0]
    finally:
        plt.close(figure)

    segments: list[dict] = []
    for vertices in raw_segments:
        points = np.asarray(vertices, dtype=np.float64)
        if points.shape[0] < int(minimum_points):
            continue
        mean_longitude = float(np.mean(points[:, 0]))
        if mean_longitude < 0.0 or mean_longitude >= 360.0:
            continue
        length_deg, length_rsun = _spherical_length(points[:, 0], points[:, 1], radius)
        if length_deg < float(minimum_length_deg):
            continue
        segments.append(
            {
                "longitude_unwrapped_deg": points[:, 0],
                "longitude_deg": np.mod(points[:, 0], 360.0),
                "latitude_deg": points[:, 1],
                "length_deg": length_deg,
                "length_rsun": length_rsun,
            }
        )
    return segments


def _write_fields_fits(path: Path, header: fits.Header, source: str, cr: int, radii: tuple[float, ...],
                       maps: list[np.ndarray], methods: list[str], sigma_cells: float) -> None:
    hdus: list[fits.hdu.base.ExtensionHDU] = []
    primary_header = header.copy()
    primary_header["CONTENT"] = "Level 4 PFSS Br maps for neutral-line diagnostics"
    primary_header["PRODLEV"] = 4
    primary_header["SRCNAME"] = source.upper()
    primary_header["CAR_ROT"] = int(cr)
    primary_header["NHEIGHT"] = len(radii)
    primary_header["NLSIGMA"] = (float(sigma_cells), "Gaussian contour smoothing [CEA cells]")
    primary_header.add_history("PFSS is current-free and these products do not represent physical current density.")
    for index, (radius, data, method) in enumerate(zip(radii, maps, methods)):
        image_header = header.copy()
        image_header["CONTENT"] = _diagnostic_type(radius, radii[-1])
        image_header["RADIUS"] = (float(radius), "Heliocentric radius [R_sun]")
        image_header["BUNIT"] = "G"
        image_header["SAMPLE"] = method[:68]
        image_header["DIAGTYPE"] = _diagnostic_type(radius, radii[-1])[:68]
        if index == 0:
            primary_header.extend(image_header, update=True)
            hdus.append(fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32), header=primary_header))
        else:
            hdus.append(
                fits.ImageHDU(data=np.asarray(data, dtype=np.float32), header=image_header, name=_radius_tag(radius))
            )
    fits.HDUList(hdus).writeto(path, overwrite=True, checksum=True)


def _write_coordinates(path: Path, source: str, cr: int, radii: tuple[float, ...], rss: float,
                       contours: list[list[dict]]) -> int:
    row_count = 0
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "source",
                "carrington_rotation",
                "radius_rsun",
                "diagnostic_type",
                "contour_id",
                "point_index",
                "longitude_deg",
                "longitude_unwrapped_deg",
                "latitude_deg",
                "contour_length_deg",
                "contour_length_rsun",
            )
        )
        for radius, radius_contours in zip(radii, contours):
            diagnostic_type = _diagnostic_type(radius, rss)
            for contour_id, segment in enumerate(radius_contours):
                for point_index, (lon, lon_unwrapped, lat) in enumerate(
                    zip(
                        segment["longitude_deg"],
                        segment["longitude_unwrapped_deg"],
                        segment["latitude_deg"],
                    )
                ):
                    writer.writerow(
                        (
                            source.upper(),
                            int(cr),
                            f"{radius:.6f}",
                            diagnostic_type,
                            int(contour_id),
                            int(point_index),
                            f"{lon:.10f}",
                            f"{lon_unwrapped:.10f}",
                            f"{lat:.10f}",
                            f"{segment['length_deg']:.10f}",
                            f"{segment['length_rsun']:.10f}",
                        )
                    )
                    row_count += 1
    return row_count


def _robust_limit(data: np.ndarray) -> float:
    finite = np.abs(np.asarray(data, dtype=np.float64))
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 1.0
    value = float(np.percentile(finite, 99.0))
    return value if value > 0.0 else 1.0


def _plot_quicklook(path: Path, source: str, cr: int, radii: tuple[float, ...], maps: list[np.ndarray],
                    smoothed: list[np.ndarray]) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)
    for axis, radius, data, extraction_field in zip(axes.flat, radii, maps, smoothed):
        longitude, latitude = _map_coordinates(data.shape)
        limit = _robust_limit(data)
        image = axis.pcolormesh(longitude, latitude, data, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="auto")
        axis.contour(longitude, latitude, extraction_field, levels=[0.0], colors="black", linewidths=0.75)
        axis.set_title(f"r = {radius:.2f} R_sun")
        axis.set_xlim(0.0, 360.0)
        axis.set_ylim(-90.0, 90.0)
        axis.set_xlabel("Carrington longitude (deg)")
        axis.set_ylabel("Latitude (deg)")
        figure.colorbar(image, ax=axis, label="Br (G)", fraction=0.035, pad=0.02)
    for axis in axes.flat[len(radii):]:
        axis.axis("off")
    figure.suptitle(f"CR{cr} {source.upper()} PFSS neutral-line diagnostics", fontsize=15)
    figure.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)


def write_neutral_line_product(level2: Level2Product, level1_data: np.ndarray, valid_mask: np.ndarray,
                               level1_header: fits.Header, source: str, cr: int, output_dir: str | Path,
                               radii_rsun: tuple[float, ...] = DEFAULT_RADII_RSUN,
                               sigma_cells: float = 1.0, minimum_points: int = 4,
                               minimum_length_deg: float = 1.0) -> NeutralLineProduct:
    started = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = product_stem(cr, source)
    fields_fits = out_dir / f"{stem}_level4_neutral_line_fields.fits"
    coordinates_csv = out_dir / f"{stem}_level4_neutral_line_coordinates.csv"
    quicklook_png = out_dir / f"{stem}_level4_neutral_lines.png"
    qc_path = out_dir / f"{stem}_level4_neutral_lines_qc.json"

    rss = float(level2.qc["rss_rsun"])
    radii = tuple(float(value) for value in radii_rsun)
    if not np.isclose(radii[0], 1.0) or not np.isclose(radii[-1], rss):
        raise ValueError(f"Neutral-line radii must begin at 1.0 and end at rss={rss}, got {radii}")

    maps: list[np.ndarray] = []
    methods: list[str] = []
    smoothed: list[np.ndarray] = []
    contours: list[list[dict]] = []
    radius_qc: list[dict] = []
    for radius in radii:
        data, method = sample_br_at_radius(level2, level1_data, radius)
        extraction_mask = valid_mask if np.isclose(radius, 1.0) else np.ones(data.shape, dtype=bool)
        extraction_field = smooth_for_contours(data, extraction_mask, sigma_cells)
        segments = extract_zero_contours(
            extraction_field,
            radius,
            minimum_points=minimum_points,
            minimum_length_deg=minimum_length_deg,
        )
        maps.append(data)
        methods.append(method)
        smoothed.append(extraction_field)
        contours.append(segments)
        radius_qc.append(
            {
                "radius_rsun": radius,
                "diagnostic_type": _diagnostic_type(radius, rss),
                "field_sampling": method,
                "contour_count": len(segments),
                "coordinate_point_count": int(sum(len(item["latitude_deg"]) for item in segments)),
                "total_contour_length_deg": float(sum(item["length_deg"] for item in segments)),
                "total_contour_length_rsun": float(sum(item["length_rsun"] for item in segments)),
            }
        )

    _write_fields_fits(fields_fits, level1_header, source, cr, radii, maps, methods, sigma_cells)
    row_count = _write_coordinates(coordinates_csv, source, cr, radii, rss, contours)
    _plot_quicklook(quicklook_png, source, cr, radii, maps, smoothed)

    qc = {
        "product_level": 4,
        "source": source.upper(),
        "carrington_rotation": int(cr),
        "radii_rsun": list(radii),
        "contour_level_g": 0.0,
        "contour_smoothing": {
            "method": "normalized Gaussian filter",
            "sigma_cea_cells": float(sigma_cells),
            "latitude_boundary": "nearest",
            "longitude_boundary": "periodic",
            "level1_invalid_cells_excluded": True,
        },
        "minimum_contour_points": int(minimum_points),
        "minimum_contour_length_deg": float(minimum_length_deg),
        "radial_interpolation": "linear on native PFSS log-radius coordinate",
        "longitude_seam_handling": "one-column periodic extension; normalized and unwrapped longitudes are both released",
        "coordinate_row_count": int(row_count),
        "radius_diagnostics": radius_qc,
        "fields_fits": fields_fits.name,
        "fields_fits_sha256": sha256_file(fields_fits),
        "coordinates_csv": coordinates_csv.name,
        "coordinates_csv_sha256": sha256_file(coordinates_csv),
        "quicklook_png": quicklook_png.name,
        "quicklook_png_sha256": sha256_file(quicklook_png),
        "scientific_interpretation": {
            "pfss_assumption": "curl(B)=0; no physical coronal current density is computed",
            "photosphere": "The r=1.0 R_sun Br=0 contour is the photospheric polarity-inversion line.",
            "intermediate": "Intermediate Br=0 contours are height-dependent neutral lines or polarity-separation structures.",
            "source_surface": "The r=Rss Br=0 contour is only a geometric proxy for the base of the heliospheric current sheet.",
        },
        "write_seconds": float(time.perf_counter() - started),
    }
    write_json(qc_path, qc)
    return NeutralLineProduct(fields_fits, coordinates_csv, quicklook_png, qc_path, qc)
