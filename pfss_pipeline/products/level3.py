"""Create reproducible Level 3 VTK surfaces and traced field lines."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista as pv
from astropy import units as u
from astropy.coordinates import SkyCoord

from hsoc_pfss_to_vtk_merged import fieldlines_to_polydata

from .common import product_stem, sha256_file, write_json


@dataclass
class Level3Product:
    photosphere_vtp: Path
    source_surface_vtp: Path
    field_lines_vtp: Path
    seeds_csv: Path
    qc_path: Path
    field_lines_polydata: pv.PolyData
    qc: dict

    def paths(self) -> list[Path]:
        return [self.photosphere_vtp, self.source_surface_vtp, self.field_lines_vtp, self.seeds_csv, self.qc_path]


def _uniform_area_lonlat(n: int, lat_max_deg: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    longitude = rng.random(n) * 360.0
    sin_min = np.sin(np.deg2rad(-lat_max_deg))
    sin_max = np.sin(np.deg2rad(lat_max_deg))
    sin_latitude = rng.random(n) * (sin_max - sin_min) + sin_min
    latitude = np.rad2deg(np.arcsin(np.clip(sin_latitude, -1.0, 1.0)))
    return longitude, latitude


def _weighted_lonlat(br_map: np.ndarray, n: int, lat_max_deg: float,
                     rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    values = np.abs(np.asarray(br_map, dtype=np.float64))
    values[~np.isfinite(values)] = 0.0
    nlat, nlon = values.shape
    sin_latitude = -1.0 + 2.0 * ((np.arange(nlat) + 0.5) / nlat)
    latitude = np.rad2deg(np.arcsin(np.clip(sin_latitude, -1.0, 1.0)))
    taper = np.clip(1.0 - (np.abs(latitude) / max(lat_max_deg, 1e-6)) ** 2, 0.0, 1.0)
    taper = 0.05 + 0.95 * taper
    p99 = float(np.nanpercentile(values, 99.0)) if np.any(values > 0) else 1.0
    weights = np.clip(values, 0.0, p99) ** 0.7
    weights *= taper[:, None]
    flat_weights = weights.ravel()
    if float(np.sum(flat_weights)) <= 0.0:
        return _uniform_area_lonlat(n, lat_max_deg, rng)
    flat_weights /= np.sum(flat_weights)
    selected = rng.choice(flat_weights.size, size=n, replace=True, p=flat_weights)
    row = selected // nlon
    column = selected % nlon
    longitude = ((column + rng.random(n)) / nlon) * 360.0
    sin_position = -1.0 + 2.0 * ((row + rng.random(n)) / nlat)
    latitude = np.rad2deg(np.arcsin(np.clip(sin_position, -1.0, 1.0)))
    return longitude, np.clip(latitude, -lat_max_deg, lat_max_deg)


def make_seed_points(nseeds: int, mode: str, random_seed: int, frame, br_map: np.ndarray) -> SkyCoord:
    if int(nseeds) < 1:
        raise ValueError("nseeds must be positive")
    rng = np.random.default_rng(int(random_seed))
    nseeds = int(nseeds)
    if mode == "grid":
        nlat = max(2, int(round(np.sqrt(nseeds / 2.0))))
        nlon = int(np.ceil(nseeds / nlat))
        lon_grid, sinlat_grid = np.meshgrid(
            np.linspace(0.0, 360.0, nlon, endpoint=False),
            np.linspace(np.sin(np.deg2rad(-80.0)), np.sin(np.deg2rad(80.0)), nlat),
        )
        longitude = lon_grid.ravel()[:nseeds]
        latitude = np.rad2deg(np.arcsin(sinlat_grid.ravel()[:nseeds]))
    elif mode == "random":
        longitude, latitude = _uniform_area_lonlat(nseeds, 80.0, rng)
    elif mode == "balanced":
        n_uniform = int(round(0.6 * nseeds))
        n_weighted = nseeds - n_uniform
        lon_uniform, lat_uniform = _uniform_area_lonlat(n_uniform, 85.0, rng)
        lon_weighted, lat_weighted = _weighted_lonlat(br_map, n_weighted, 85.0, rng)
        longitude = np.concatenate((lon_uniform, lon_weighted))
        latitude = np.concatenate((lat_uniform, lat_weighted))
    else:
        raise ValueError(f"Unknown seed mode: {mode}")
    return SkyCoord(
        lon=longitude * u.deg,
        lat=latitude * u.deg,
        radius=np.ones(longitude.size) * u.solRad,
        frame=frame,
    )


def _make_tracer(max_steps: int | None):
    try:
        from pfsspy.tracing import FortranTracer as Tracer
    except ImportError:
        from pfsspy.tracing import PythonTracer as Tracer
    if max_steps is None:
        return Tracer()
    try:
        return Tracer(max_steps=int(max_steps))
    except TypeError:
        tracer = Tracer()
        if hasattr(tracer, "max_steps"):
            tracer.max_steps = int(max_steps)
        return tracer


def cea_cell_surface(data: np.ndarray, radius: float, source: str, cr: int, surface_name: str) -> pv.PolyData:
    values = np.asarray(data, dtype=np.float32)
    nlat, nlon = values.shape
    sinlat_edge = np.linspace(-1.0, 1.0, nlat + 1)
    latitude_edge = np.arcsin(np.clip(sinlat_edge, -1.0, 1.0))
    longitude_edge = np.linspace(0.0, 2.0 * np.pi, nlon + 1)
    longitude_grid, latitude_grid = np.meshgrid(longitude_edge, latitude_edge)
    cos_latitude = np.cos(latitude_grid)
    points = np.column_stack(
        (
            radius * cos_latitude.ravel() * np.cos(longitude_grid).ravel(),
            radius * cos_latitude.ravel() * np.sin(longitude_grid).ravel(),
            radius * np.sin(latitude_grid).ravel(),
        )
    )

    row = np.arange(nlat, dtype=np.int64)[:, None]
    column = np.arange(nlon, dtype=np.int64)[None, :]
    lower_left = row * (nlon + 1) + column
    lower_right = lower_left + 1
    upper_left = lower_left + (nlon + 1)
    upper_right = upper_left + 1
    faces = np.column_stack(
        (
            np.full(values.size, 4, dtype=np.int64),
            lower_left.ravel(),
            lower_right.ravel(),
            upper_right.ravel(),
            upper_left.ravel(),
        )
    ).ravel()
    surface = pv.PolyData(points, faces)
    surface.cell_data["B_r_G"] = values.ravel(order="C")
    surface.cell_data["abs_B_r_G"] = np.abs(values).ravel(order="C")
    surface.field_data["product_level"] = np.asarray([3], dtype=np.int16)
    surface.field_data["carrington_rotation"] = np.asarray([int(cr)], dtype=np.int32)
    surface.field_data["radius_rsun"] = np.asarray([float(radius)], dtype=np.float64)
    surface.field_data["source"] = np.asarray([source.upper()])
    surface.field_data["surface"] = np.asarray([surface_name])
    surface.set_active_scalars("B_r_G", preference="cell")
    return surface


def _add_line_diagnostics(polydata: pv.PolyData) -> None:
    lengths: list[float] = []
    apex_radius: list[float] = []
    footpoint_lon: list[float] = []
    footpoint_lat: list[float] = []
    line_id_by_point = np.full(polydata.n_points, -1, dtype=np.int32)

    for line_id in range(polydata.n_cells):
        cell = polydata.get_cell(line_id)
        points = np.asarray(cell.points, dtype=np.float64)
        point_ids = np.asarray(cell.point_ids, dtype=np.int64)
        line_id_by_point[point_ids] = line_id
        segment = np.diff(points, axis=0)
        lengths.append(float(np.sum(np.linalg.norm(segment, axis=1))))
        radius = np.linalg.norm(points, axis=1)
        apex_radius.append(float(np.max(radius)))
        footpoint_index = int(np.argmin(radius))
        point = points[footpoint_index]
        point_radius = max(float(radius[footpoint_index]), 1e-12)
        footpoint_lon.append(float(np.mod(np.rad2deg(np.arctan2(point[1], point[0])), 360.0)))
        footpoint_lat.append(float(np.rad2deg(np.arcsin(np.clip(point[2] / point_radius, -1.0, 1.0)))))

    polydata.point_data["line_id"] = line_id_by_point
    polydata.cell_data["length_rsun"] = np.asarray(lengths, dtype=np.float32)
    polydata.cell_data["apex_radius_rsun"] = np.asarray(apex_radius, dtype=np.float32)
    polydata.cell_data["footpoint_longitude_deg"] = np.asarray(footpoint_lon, dtype=np.float32)
    polydata.cell_data["footpoint_latitude_deg"] = np.asarray(footpoint_lat, dtype=np.float32)


def _trace_point_count(field_line) -> int:
    coordinates = getattr(field_line, "coords", getattr(field_line, "_coords", None))
    if coordinates is None:
        return 0
    try:
        return int(coordinates.size)
    except (AttributeError, TypeError):
        try:
            return int(len(coordinates))
        except TypeError:
            return 0


def _write_seeds(path: Path, seeds: SkyCoord, point_counts: list[int]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "seed_id",
                "carrington_longitude_deg",
                "latitude_deg",
                "radius_rsun",
                "trace_point_count",
                "has_exportable_geometry",
            )
        )
        for index, (longitude, latitude, radius, point_count) in enumerate(
            zip(
                seeds.lon.to_value(u.deg),
                seeds.lat.to_value(u.deg),
                seeds.radius.to_value(u.solRad),
                point_counts,
            )
        ):
            writer.writerow(
                (
                    index,
                    f"{longitude:.12g}",
                    f"{latitude:.12g}",
                    f"{radius:.12g}",
                    int(point_count),
                    int(point_count >= 2),
                )
            )


def _class_counts(polydata: pv.PolyData) -> dict[str, int]:
    classes = np.asarray(polydata.cell_data.get("line_class", np.empty(0)), dtype=np.int8)
    return {
        "closed": int(np.count_nonzero(classes == 0)),
        "open_positive": int(np.count_nonzero(classes == 1)),
        "open_negative": int(np.count_nonzero(classes == -1)),
        "ambiguous": int(np.count_nonzero(classes == 2)),
    }


def write_level3_product(pfss_output, level1_path: Path, level1_data: np.ndarray, source_surface_br: np.ndarray,
                         source: str, cr: int, output_dir: str | Path, nseeds: int = 1200,
                         seed_mode: str = "balanced", random_seed: int = 2026, max_steps: int | None = 6000,
                         keep_ambiguous: bool = True) -> Level3Product:
    stage_started = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = product_stem(cr, source)
    photosphere_vtp = out_dir / f"{stem}_level3_photosphere_br.vtp"
    source_surface_vtp = out_dir / f"{stem}_level3_source_surface_br.vtp"
    field_lines_vtp = out_dir / f"{stem}_level3_field_lines.vtp"
    seeds_csv = out_dir / f"{stem}_level3_seeds.csv"
    qc_path = out_dir / f"{stem}_level3_qc.json"

    photosphere = cea_cell_surface(level1_data, 1.0, source, cr, "photosphere")
    source_surface = cea_cell_surface(source_surface_br, float(pfss_output.grid.rss), source, cr, "source_surface")
    photosphere.save(photosphere_vtp, binary=True)
    source_surface.save(source_surface_vtp, binary=True)

    seeds = make_seed_points(nseeds, seed_mode, random_seed, pfss_output.coordinate_frame, level1_data)
    tracer = _make_tracer(max_steps)
    trace_started = time.perf_counter()
    field_lines = tracer.trace(seeds, pfss_output)
    trace_seconds = time.perf_counter() - trace_started
    point_counts = [_trace_point_count(field_line) for field_line in field_lines]
    exportable_seed_ids = np.flatnonzero(np.asarray(point_counts) >= 2).astype(np.int32)
    _write_seeds(seeds_csv, seeds, point_counts)
    polydata = fieldlines_to_polydata(
        field_lines,
        rss=float(pfss_output.grid.rss),
        keep_ambiguous=bool(keep_ambiguous),
        polar_stretch_max=0.0,
    )
    if polydata.n_cells == 0:
        raise RuntimeError(f"No Level 3 field lines were exported for {source} CR{cr}")
    _add_line_diagnostics(polydata)
    if polydata.n_cells == exportable_seed_ids.size:
        polydata.cell_data["seed_id"] = exportable_seed_ids
    polydata.field_data["product_level"] = np.asarray([3], dtype=np.int16)
    polydata.field_data["carrington_rotation"] = np.asarray([int(cr)], dtype=np.int32)
    polydata.field_data["source_surface_radius_rsun"] = np.asarray([float(pfss_output.grid.rss)])
    polydata.field_data["random_seed"] = np.asarray([int(random_seed)], dtype=np.int64)
    polydata.field_data["source"] = np.asarray([source.upper()])
    polydata.save(field_lines_vtp, binary=True)

    counts = _class_counts(polydata)
    lengths = np.asarray(polydata.cell_data["length_rsun"], dtype=np.float64)
    unexported_count = int(len(field_lines) - polydata.n_cells)
    qc = {
        "product_level": 3,
        "source": source.upper(),
        "carrington_rotation": int(cr),
        "input_level1_file": level1_path.name,
        "input_level1_sha256": sha256_file(level1_path),
        "photosphere_vtp": photosphere_vtp.name,
        "photosphere_vtp_sha256": sha256_file(photosphere_vtp),
        "source_surface_vtp": source_surface_vtp.name,
        "source_surface_vtp_sha256": sha256_file(source_surface_vtp),
        "field_lines_vtp": field_lines_vtp.name,
        "field_lines_vtp_sha256": sha256_file(field_lines_vtp),
        "seeds_csv": seeds_csv.name,
        "seeds_csv_sha256": sha256_file(seeds_csv),
        "seed_mode": seed_mode,
        "random_seed": int(random_seed),
        "requested_seed_count": int(nseeds),
        "actual_seed_count": int(len(seeds)),
        "traced_line_count": int(len(field_lines)),
        "exported_line_count": int(polydata.n_cells),
        "unexported_or_degenerate_line_count": unexported_count,
        "trace_export_fraction": float(polydata.n_cells / max(len(field_lines), 1)),
        "trace_geometry_valid_count": int(exportable_seed_ids.size),
        "exported_point_count": int(polydata.n_points),
        "keep_ambiguous": bool(keep_ambiguous),
        "line_class_counts": counts,
        "line_length_rsun": {
            "minimum": float(np.min(lengths)),
            "median": float(np.median(lengths)),
            "maximum": float(np.max(lengths)),
        },
        "max_steps": int(max_steps) if max_steps is not None else None,
        "trace_seconds": float(trace_seconds),
        "write_and_diagnostics_seconds": float(time.perf_counter() - stage_started - trace_seconds),
        "stage_seconds": float(time.perf_counter() - stage_started),
        "trace_quality_warning": (
            f"{unexported_count} traced seeds did not produce exportable VTK polylines; see seed trace_point_count."
            if unexported_count > 0
            else ""
        ),
        "geometry_note": "No display-only polar stretch is applied to publication coordinates.",
    }
    write_json(qc_path, qc)
    return Level3Product(
        photosphere_vtp=photosphere_vtp,
        source_surface_vtp=source_surface_vtp,
        field_lines_vtp=field_lines_vtp,
        seeds_csv=seeds_csv,
        qc_path=qc_path,
        field_lines_polydata=polydata,
        qc=qc,
    )
