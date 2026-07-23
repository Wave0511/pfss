"""Build a compact dual-rotation neutral-line figure from formal Level 4 files."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits


def _coordinates(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    nlat, nlon = shape
    longitude = (np.arange(nlon, dtype=np.float64) + 0.5) * (360.0 / nlon)
    sine_latitude = -1.0 + 2.0 * ((np.arange(nlat, dtype=np.float64) + 0.5) / nlat)
    return longitude, np.rad2deg(np.arcsin(np.clip(sine_latitude, -1.0, 1.0)))


def _read_fields(path: Path) -> tuple[int, str, list[float], list[np.ndarray]]:
    with fits.open(path, memmap=False) as hdus:
        cr = int(hdus[0].header["CAR_ROT"])
        source = str(hdus[0].header["SRCNAME"]).upper()
        radii = [float(hdu.header["RADIUS"]) for hdu in hdus]
        fields = [np.asarray(hdu.data, dtype=np.float64) for hdu in hdus]
    return cr, source, radii, fields


def _read_contours(path: Path) -> dict[tuple[float, int], tuple[np.ndarray, np.ndarray]]:
    values: dict[tuple[float, int], list[tuple[int, float, float]]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (float(row["radius_rsun"]), int(row["contour_id"]))
            values[key].append(
                (int(row["point_index"]), float(row["longitude_deg"]), float(row["latitude_deg"]))
            )
    output: dict[tuple[float, int], tuple[np.ndarray, np.ndarray]] = {}
    for key, points in values.items():
        points.sort(key=lambda item: item[0])
        longitude = np.asarray([item[1] for item in points], dtype=np.float64)
        latitude = np.asarray([item[2] for item in points], dtype=np.float64)
        seam = np.flatnonzero(np.abs(np.diff(longitude)) > 180.0) + 1
        if seam.size:
            longitude = np.insert(longitude, seam, np.nan)
            latitude = np.insert(latitude, seam, np.nan)
        output[key] = longitude, latitude
    return output


def _robust_limit(fields: list[np.ndarray]) -> float:
    finite = np.concatenate([np.abs(field[np.isfinite(field)]) for field in fields])
    if not finite.size:
        return 1.0
    limit = float(np.percentile(finite, 99.0))
    return limit if limit > 0.0 else 1.0


def build_figure(rotations: list[tuple[Path, Path]], output_path: Path) -> None:
    if len(rotations) != 2:
        raise ValueError("Exactly two rotations are required for the 2 x 5 figure")
    datasets = []
    for fields_path, coordinates_path in rotations:
        cr, source, radii, fields = _read_fields(fields_path)
        datasets.append((cr, source, radii, fields, _read_contours(coordinates_path)))
    if datasets[0][1] != datasets[1][1] or datasets[0][2] != datasets[1][2]:
        raise ValueError("Both inputs must have the same source and diagnostic radii")

    radii = datasets[0][2]
    limits = [_robust_limit([dataset[3][index] for dataset in datasets]) for index in range(len(radii))]
    figure, axes = plt.subplots(2, len(radii), figsize=(18, 6.3), sharex=True, sharey=True, constrained_layout=True)
    for row, (cr, source, _, fields, contours) in enumerate(datasets):
        for column, (radius, field, limit) in enumerate(zip(radii, fields, limits)):
            axis = axes[row, column]
            longitude, latitude = _coordinates(field.shape)
            image = axis.pcolormesh(
                longitude,
                latitude,
                field,
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                shading="auto",
                rasterized=True,
            )
            for (line_radius, _), (line_longitude, line_latitude) in contours.items():
                if np.isclose(line_radius, radius):
                    axis.plot(line_longitude, line_latitude, color="black", linewidth=0.45)
            if row == 0:
                axis.set_title(rf"$r = {radius:.2f}\,R_\odot$")
            if column == 0:
                axis.set_ylabel(f"CR{cr}\nLatitude (deg)")
            if row == 1:
                axis.set_xlabel("Carrington longitude (deg)")
            axis.set_xlim(0.0, 360.0)
            axis.set_ylim(-90.0, 90.0)
            axis.set_xticks((0.0, 180.0, 360.0))
            axis.set_yticks((-60.0, 0.0, 60.0))
            if row == 1:
                figure.colorbar(image, ax=axes[:, column], label=r"$B_r$ (G)", fraction=0.035, pad=0.015)
    figure.suptitle(f"{datasets[0][1]} PFSS neutral-line evolution", fontsize=14)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=240, bbox_inches="tight", pad_inches=0.06)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rotation",
        action="append",
        nargs=2,
        metavar=("FIELDS_FITS", "COORDINATES_CSV"),
        required=True,
        help="Repeat exactly twice, once for each rotation.",
    )
    parser.add_argument("--out", required=True, help="Output PNG path.")
    args = parser.parse_args()
    build_figure([(Path(item[0]), Path(item[1])) for item in args.rotation], Path(args.out))


if __name__ == "__main__":
    main()
