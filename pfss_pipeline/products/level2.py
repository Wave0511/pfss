"""Persist the complete native staggered-grid PFSS solution as Level 2."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from astropy.io import fits

from .common import package_version, product_stem, sha256_file, write_json


@dataclass
class Level2Product:
    hdf5_path: Path
    source_surface_fits: Path
    qc_path: Path
    br_face: object
    btheta_face: object
    bphi_face: object
    source_surface_br: np.ndarray
    radial_profile: dict[str, np.ndarray]
    qc: dict

    def paths(self) -> list[Path]:
        return [self.hdf5_path, self.source_surface_fits, self.qc_path]


def _write_coordinate(dataset_group, name: str, values: np.ndarray, units: str, description: str) -> None:
    dataset = dataset_group.create_dataset(name, data=np.asarray(values, dtype=np.float64))
    dataset.attrs["units"] = units
    dataset.attrs["description"] = description


def _write_component(group, name: str, quantity, radial_axis: np.ndarray, latitude_axis: np.ndarray,
                     longitude_axis: np.ndarray, description: str) -> None:
    shape = (quantity.shape[2], quantity.shape[1], quantity.shape[0])
    chunks = (1, min(90, shape[1]), min(180, shape[2]))
    dataset = group.create_dataset(
        name,
        shape=shape,
        dtype=np.float32,
        chunks=chunks,
        compression="gzip",
        compression_opts=4,
        shuffle=True,
        fletcher32=True,
    )
    values = quantity.to_value()
    for radial_index in range(shape[0]):
        dataset[radial_index] = values[:, :, radial_index].T.astype(np.float32, copy=False)
    dataset.attrs["units"] = str(quantity.unit)
    dataset.attrs["dimension_order"] = "radius,sin_latitude,carrington_longitude"
    dataset.attrs["radius_coordinate"] = radial_axis
    dataset.attrs["latitude_coordinate"] = latitude_axis
    dataset.attrs["longitude_coordinate"] = longitude_axis
    dataset.attrs["description"] = description


def _radial_flux_profile(br_face, radius_edges: np.ndarray) -> dict[str, np.ndarray]:
    values = br_face.to_value()
    cell_area_sr = 4.0 * np.pi / float(values.shape[0] * values.shape[1])
    signed = np.sum(values, axis=(0, 1), dtype=np.float64) * cell_area_sr * radius_edges**2
    unsigned = np.sum(np.abs(values), axis=(0, 1), dtype=np.float64) * cell_area_sr * radius_edges**2
    mean_abs = np.mean(np.abs(values), axis=(0, 1), dtype=np.float64)
    rms = np.sqrt(np.mean(values**2, axis=(0, 1), dtype=np.float64))
    return {
        "radius_rsun": radius_edges.astype(np.float64),
        "signed_flux_g_sr_rsun2": signed,
        "unsigned_flux_g_sr_rsun2": unsigned,
        "mean_abs_br_g": mean_abs,
        "rms_br_g": rms,
    }


def write_level2_product(pfss_output, level1_path: Path, level1_header: fits.Header, source: str, cr: int,
                         output_dir: str | Path, solve_seconds: float) -> Level2Product:
    started = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = product_stem(cr, source)
    hdf5_path = out_dir / f"{stem}_level2_pfss_native_grid.h5"
    source_surface_fits = out_dir / f"{stem}_level2_source_surface_br.fits"
    qc_path = out_dir / f"{stem}_level2_qc.json"
    temporary_hdf5 = hdf5_path.with_suffix(".h5.tmp")

    br_face, btheta_face, bphi_face = pfss_output.bc
    grid = pfss_output.grid
    lon_center = np.rad2deg(grid.pc)
    lon_edge = np.rad2deg(grid.pg)
    sinlat_center = grid.sc
    sinlat_edge = grid.sg
    lat_center = np.rad2deg(np.arcsin(np.clip(sinlat_center, -1.0, 1.0)))
    lat_edge = np.rad2deg(np.arcsin(np.clip(sinlat_edge, -1.0, 1.0)))
    radius_center = np.exp(grid.rc)
    radius_edge = np.exp(grid.rg)
    radial_profile = _radial_flux_profile(br_face, radius_edge)

    if temporary_hdf5.exists():
        temporary_hdf5.unlink()
    with h5py.File(temporary_hdf5, "w") as handle:
        handle.attrs["content"] = "Level 2 complete PFSS magnetic-field solution"
        handle.attrs["product_level"] = 2
        handle.attrs["source"] = source.upper()
        handle.attrs["carrington_rotation"] = int(cr)
        handle.attrs["input_level1_file"] = level1_path.name
        handle.attrs["input_level1_sha256"] = sha256_file(level1_path)
        handle.attrs["pfsspy_version"] = package_version("pfsspy")
        handle.attrs["nrho"] = int(grid.nr)
        handle.attrs["source_surface_radius_rsun"] = float(grid.rss)
        handle.attrs["grid_type"] = "PFSSPy native staggered DuMFriC grid"
        handle.attrs["component_convention"] = "physics spherical: Br, Btheta (southward), Bphi (eastward)"

        coordinates = handle.create_group("coordinates")
        _write_coordinate(coordinates, "carrington_longitude_center_deg", lon_center, "deg", "Cell centers")
        _write_coordinate(coordinates, "carrington_longitude_edge_deg", lon_edge, "deg", "Cell edges")
        _write_coordinate(coordinates, "sin_latitude_center", sinlat_center, "1", "Equal-area cell centers")
        _write_coordinate(coordinates, "sin_latitude_edge", sinlat_edge, "1", "Equal-area cell edges")
        _write_coordinate(coordinates, "latitude_center_deg", lat_center, "deg", "Latitude at sin-latitude centers")
        _write_coordinate(coordinates, "latitude_edge_deg", lat_edge, "deg", "Latitude at sin-latitude edges")
        _write_coordinate(coordinates, "radius_center_rsun", radius_center, "R_sun", "Radial cell centers")
        _write_coordinate(coordinates, "radius_edge_rsun", radius_edge, "R_sun", "Radial cell faces")

        fields = handle.create_group("field_face_centered")
        _write_component(
            fields,
            "br_g",
            br_face,
            "/coordinates/radius_edge_rsun",
            "/coordinates/sin_latitude_center",
            "/coordinates/carrington_longitude_center_deg",
            "Radial field on constant-radius cell faces",
        )
        _write_component(
            fields,
            "btheta_g",
            btheta_face,
            "/coordinates/radius_center_rsun",
            "/coordinates/sin_latitude_edge",
            "/coordinates/carrington_longitude_center_deg",
            "Colatitudinal field on constant-theta cell faces; positive points south",
        )
        _write_component(
            fields,
            "bphi_g",
            bphi_face,
            "/coordinates/radius_center_rsun",
            "/coordinates/sin_latitude_center",
            "/coordinates/carrington_longitude_edge_deg",
            "Azimuthal field on constant-longitude cell faces; positive points east",
        )

        boundary = handle.create_dataset(
            "boundary/photosphere_br_input_g",
            data=np.asarray(pfss_output.input_map.data, dtype=np.float32),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fletcher32=True,
        )
        boundary.attrs["units"] = "G"
        boundary.attrs["dimension_order"] = "sin_latitude,carrington_longitude"

        profile_group = handle.create_group("diagnostics/radial_flux_profile")
        for name, values in radial_profile.items():
            profile_group.create_dataset(name, data=values)
    temporary_hdf5.replace(hdf5_path)

    source_surface_br = br_face[:, :, -1].to_value().T.astype(np.float32)
    header = level1_header.copy()
    header["CONTENT"] = "Level 2 PFSS source-surface radial magnetic field"
    header["PRODLEV"] = (2, "Data product level")
    header["PFSSVER"] = package_version("pfsspy")
    header["NRHO"] = (int(grid.nr), "PFSS radial cells")
    header["RSS"] = (float(grid.rss), "Source-surface radius [Rsun]")
    header["L1FILE"] = level1_path.name
    header["L1SHA"] = sha256_file(level1_path)
    header.add_history("Computed with PFSSPy on its native staggered finite-volume grid.")
    fits.PrimaryHDU(data=source_surface_br, header=header).writeto(
        source_surface_fits, overwrite=True, checksum=True
    )

    boundary_model = br_face[:, :, 0].to_value().T
    boundary_input = np.asarray(pfss_output.input_map.data, dtype=np.float64)
    boundary_residual = boundary_model - boundary_input
    qc = {
        "product_level": 2,
        "source": source.upper(),
        "carrington_rotation": int(cr),
        "input_level1_file": level1_path.name,
        "input_level1_sha256": sha256_file(level1_path),
        "hdf5_file": hdf5_path.name,
        "hdf5_sha256": sha256_file(hdf5_path),
        "source_surface_fits": source_surface_fits.name,
        "source_surface_sha256": sha256_file(source_surface_fits),
        "nrho": int(grid.nr),
        "rss_rsun": float(grid.rss),
        "native_component_shapes_phi_s_r": {
            "br": tuple(int(value) for value in br_face.shape),
            "btheta": tuple(int(value) for value in btheta_face.shape),
            "bphi": tuple(int(value) for value in bphi_face.shape),
        },
        "stored_component_dimension_order": "radius,sin_latitude,carrington_longitude",
        "boundary_reproduction_rmse_g": float(np.sqrt(np.mean(boundary_residual**2))),
        "boundary_reproduction_max_abs_g": float(np.max(np.abs(boundary_residual))),
        "max_abs_signed_flux_g_sr_rsun2": float(np.max(np.abs(radial_profile["signed_flux_g_sr_rsun2"]))),
        "photosphere_unsigned_flux_g_sr_rsun2": float(radial_profile["unsigned_flux_g_sr_rsun2"][0]),
        "source_surface_unsigned_flux_g_sr_rsun2": float(radial_profile["unsigned_flux_g_sr_rsun2"][-1]),
        "solve_seconds": float(solve_seconds),
        "write_seconds": float(time.perf_counter() - started),
    }
    write_json(qc_path, qc)
    return Level2Product(
        hdf5_path=hdf5_path,
        source_surface_fits=source_surface_fits,
        qc_path=qc_path,
        br_face=br_face,
        btheta_face=btheta_face,
        bphi_face=bphi_face,
        source_surface_br=source_surface_br,
        radial_profile=radial_profile,
        qc=qc,
    )
