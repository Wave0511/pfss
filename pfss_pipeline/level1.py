# -*- coding: utf-8 -*-
"""Build reproducible Level 1 Carrington CEA radial-field products."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Level1Product:
    fits_path: Path
    mask_path: Path
    png_path: Path | None
    qc_path: Path
    source: str
    cr: int | None
    input_shape: tuple[int, int]
    output_shape: tuple[int, int]
    valid_fraction: float
    filled_pixel_count: int
    flux_correction_g: float
    net_flux_before_g_sr: float
    net_flux_after_g_sr: float

    def output_paths(self) -> list[str]:
        paths = [str(self.fits_path), str(self.mask_path), str(self.qc_path)]
        if self.png_path is not None:
            paths.append(str(self.png_path))
        return paths


def add_level1_arguments(parser) -> None:
    """Add common Level 1 output controls to an argparse parser."""
    parser.add_argument("--level1_nlat", type=int, default=360, help="Level 1 common-grid latitude cells.")
    parser.add_argument("--level1_nlon", type=int, default=720, help="Level 1 common-grid longitude cells.")
    parser.add_argument("--level1_vabs", type=float, default=25.0, help="Symmetric Level 1 PNG color limit in Gauss.")
    parser.add_argument("--skip_level1_png", action="store_true", help="Write Level 1 FITS/QC but skip its PNG preview.")


def read_first_2d_fits(path: str | Path) -> tuple[np.ndarray, fits.Header, int]:
    path = Path(path)
    with fits.open(path, memmap=False) as hdul:
        for index, hdu in enumerate(hdul):
            if hdu.data is None:
                continue
            data = np.squeeze(np.asarray(hdu.data, dtype=np.float64))
            if data.ndim == 2:
                data[~np.isfinite(data)] = np.nan
                return data, hdu.header.copy(), index
    raise ValueError(f"No 2D image HDU found in {path}")


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def infer_carrington_rotation(header: fits.Header, path: str | Path, explicit_cr: int | None = None) -> int | None:
    if explicit_cr is not None:
        return int(explicit_cr)

    for key in ("CAR_ROT", "CARROT", "CARR_ROT", "CR_ROT", "CRNUM", "CARRINGTON"):
        value = header.get(key)
        if value is None:
            continue
        try:
            return int(round(float(value)))
        except (TypeError, ValueError):
            continue

    text = str(path)
    for pattern in (
        r"(?:CAR_ROT|CARROT|CR)[_\-.]?(\d{4})",
        r"c(\d{4})(?:[_\-.]|$)",
        r"polfil_720s\.(\d{4})",
    ):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _nonperiodic_overlap_matrix(n_source: int, n_target: int, start: float, stop: float) -> csr_matrix:
    source_edges = np.linspace(start, stop, n_source + 1, dtype=np.float64)
    target_edges = np.linspace(start, stop, n_target + 1, dtype=np.float64)
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []

    source_index = 0
    target_index = 0
    while source_index < n_source and target_index < n_target:
        left = max(source_edges[source_index], target_edges[target_index])
        right = min(source_edges[source_index + 1], target_edges[target_index + 1])
        if right > left:
            rows.append(target_index)
            cols.append(source_index)
            values.append(float(right - left))

        source_right = source_edges[source_index + 1]
        target_right = target_edges[target_index + 1]
        if source_right <= target_right + 1e-14:
            source_index += 1
        if target_right <= source_right + 1e-14:
            target_index += 1

    return csr_matrix((values, (rows, cols)), shape=(n_target, n_source), dtype=np.float64)


def _longitude_centers(header: fits.Header, nlon: int) -> np.ndarray:
    try:
        step = float(header.get("CDELT1", 360.0 / nlon))
        crpix = float(header.get("CRPIX1", 1.0))
        crval = float(header.get("CRVAL1", 0.0))
    except (TypeError, ValueError):
        step = 360.0 / nlon
        crpix = 1.0
        crval = 0.0

    if not np.isfinite(step) or abs(step) < 1e-12 or not np.isclose(abs(step) * nlon, 360.0, rtol=0.02):
        step = 360.0 / nlon
        crpix = 1.0
        crval = 0.0

    pixel = np.arange(nlon, dtype=np.float64) + 1.0
    return np.mod(crval + (pixel - crpix) * step, 360.0)


def canonicalize_cea_for_display(data: np.ndarray, header: fits.Header) -> np.ndarray:
    """Order a full-Sun CEA array for a 0-to-360 degree image axis.

    FITS synoptic maps commonly store Carrington longitude with a negative
    CDELT1 or a wrapped CRVAL1. ``imshow(..., extent=(0, 360, ...))`` ignores
    that WCS and can therefore label a mirrored or rolled image incorrectly.
    This helper only reorders a copy for display; it does not interpolate or
    modify the science FITS product.
    """
    source = np.asarray(data)
    if source.ndim != 2:
        raise ValueError(f"Expected a 2D CEA array, got shape {source.shape}.")

    displayed = source
    try:
        latitude_step = float(header.get("CDELT2", 1.0))
    except (TypeError, ValueError):
        latitude_step = 1.0
    if latitude_step < 0.0:
        displayed = np.flipud(displayed)

    longitude = _longitude_centers(header, displayed.shape[1])
    order = np.argsort(longitude, kind="stable")
    return np.asarray(displayed[:, order]).copy()


def _periodic_longitude_overlap_matrix(header: fits.Header, n_source: int, n_target: int) -> csr_matrix:
    source_centers = _longitude_centers(header, n_source)
    source_width = 360.0 / float(n_source)
    target_width = 360.0 / float(n_target)

    # Canonical target centers are 0, dlon, ..., so its first edge is -dlon/2.
    target_edge_zero = -0.5 * target_width
    centers_in_target_coordinates = np.mod(source_centers - target_edge_zero, 360.0)

    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    epsilon = 1e-12

    for source_index, center in enumerate(centers_in_target_coordinates):
        interval_start = center - 0.5 * source_width
        interval_stop = center + 0.5 * source_width
        segments: list[tuple[float, float]] = []
        if interval_start < 0.0:
            segments.append((interval_start + 360.0, 360.0))
            segments.append((0.0, interval_stop))
        elif interval_stop > 360.0:
            segments.append((interval_start, 360.0))
            segments.append((0.0, interval_stop - 360.0))
        else:
            segments.append((interval_start, interval_stop))

        for segment_start, segment_stop in segments:
            if segment_stop - segment_start <= epsilon:
                continue
            first_target = max(0, int(math.floor(segment_start / target_width)))
            last_target = min(n_target - 1, int(math.ceil(segment_stop / target_width - epsilon)) - 1)
            for target_index in range(first_target, last_target + 1):
                target_start = target_index * target_width
                target_stop = target_start + target_width
                overlap = min(segment_stop, target_stop) - max(segment_start, target_start)
                if overlap > epsilon:
                    rows.append(target_index)
                    cols.append(source_index)
                    values.append(float(overlap))

    matrix = csr_matrix((values, (rows, cols)), shape=(n_target, n_source), dtype=np.float64)
    source_coverage = np.asarray(matrix.sum(axis=0)).ravel()
    if not np.allclose(source_coverage, source_width, rtol=1e-7, atol=1e-9):
        raise ValueError("Longitude overlap matrix does not cover every source cell exactly once.")
    return matrix


def conservative_cea_regrid(data: np.ndarray, header: fits.Header, output_shape: tuple[int, int]) -> np.ndarray:
    """Conservatively remap a full-Sun regular CEA array to a common CEA grid."""
    out_nlat, out_nlon = (int(output_shape[0]), int(output_shape[1]))
    if out_nlat <= 0 or out_nlon <= 0:
        raise ValueError("Level 1 grid dimensions must be positive.")

    source = np.asarray(data, dtype=np.float64)
    in_nlat, in_nlon = source.shape
    try:
        latitude_step = float(header.get("CDELT2", 2.0 / in_nlat))
    except (TypeError, ValueError):
        latitude_step = 2.0 / in_nlat
    if latitude_step < 0:
        source = np.flipud(source)

    latitude_overlap = _nonperiodic_overlap_matrix(in_nlat, out_nlat, -1.0, 1.0)
    longitude_overlap = _periodic_longitude_overlap_matrix(header, in_nlon, out_nlon)

    valid = np.isfinite(source).astype(np.float64)
    values = np.where(np.isfinite(source), source, 0.0)
    latitude_numerator = latitude_overlap @ values
    latitude_denominator = latitude_overlap @ valid
    numerator = (longitude_overlap @ latitude_numerator.T).T
    denominator = (longitude_overlap @ latitude_denominator.T).T

    result = np.full((out_nlat, out_nlon), np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator > 0.0)
    return result


def balance_flux_equal_area(data: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Remove the monopole term from an equal-area CEA map."""
    balanced = np.asarray(data, dtype=np.float64).copy()
    finite = np.isfinite(balanced)
    if not finite.any():
        raise ValueError("Cannot flux-balance a Level 1 map with no finite pixels.")

    cell_area_sr = 4.0 * np.pi / float(balanced.size)
    net_before = float(np.sum(balanced[finite], dtype=np.float64) * cell_area_sr)
    valid_area_sr = float(np.count_nonzero(finite) * cell_area_sr)
    correction = net_before / valid_area_sr
    balanced[finite] -= correction
    net_after = float(np.sum(balanced[finite], dtype=np.float64) * cell_area_sr)
    return balanced, float(correction), net_before, net_after


def fill_missing_values(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Fill sparse CEA gaps while retaining the original-validity mask."""
    filled = np.asarray(data, dtype=np.float64).copy()
    valid_mask = np.isfinite(filled)
    missing_before = int(np.count_nonzero(~valid_mask))
    if missing_before == 0:
        return filled, valid_mask, 0

    nlat, nlon = filled.shape
    longitude_index = np.arange(nlon, dtype=np.float64)
    for row_index in range(nlat):
        row = filled[row_index]
        valid = np.isfinite(row)
        if valid.all() or not valid.any():
            continue
        source_index = longitude_index[valid]
        source_values = row[valid]
        periodic_index = np.concatenate((source_index - nlon, source_index, source_index + nlon))
        periodic_values = np.concatenate((source_values, source_values, source_values))
        row[~valid] = np.interp(longitude_index[~valid], periodic_index, periodic_values)

    latitude_index = np.arange(nlat, dtype=np.float64)
    for column_index in range(nlon):
        column = filled[:, column_index]
        valid = np.isfinite(column)
        if valid.all():
            continue
        if valid.any():
            column[~valid] = np.interp(latitude_index[~valid], latitude_index[valid], column[valid])
        else:
            column[:] = 0.0

    filled[~np.isfinite(filled)] = 0.0
    return filled, valid_mask, missing_before


def _copy_if_present(destination: fits.Header, source: fits.Header, keys: tuple[str, ...]) -> None:
    for key in keys:
        if key in source:
            destination[key] = source[key]


def _normalized_observation_time(source: fits.Header) -> tuple[str | None, str | None]:
    for key in ("DATE-OBS", "DATE_OBS", "DATE-AVG", "T_OBS", "T_REC"):
        value = source.get(key)
        if not value:
            continue
        text = str(value).strip()
        timesys = None
        if text.endswith("_TAI"):
            text = text[:-4]
            timesys = "TAI"
        elif text.endswith("_UTC"):
            text = text[:-4]
            timesys = "UTC"
        match = re.fullmatch(r"(\d{4})[.](\d{2})[.](\d{2})_(\d{2}):(\d{2}):(\d{2}(?:[.]\d+)?)", text)
        if match:
            text = f"{match.group(1)}-{match.group(2)}-{match.group(3)}T{match.group(4)}:{match.group(5)}:{match.group(6)}"
        return text, timesys
    return None, None


def _carrington_midpoint_time(cr: int) -> str | None:
    try:
        from sunpy.coordinates import sun

        return sun.carrington_rotation_time(float(cr) + 0.5).utc.isot
    except Exception:
        return None


def build_level1_header(
    source_header: fits.Header,
    source_name: str,
    source_file: Path,
    source_sha256: str,
    cr: int | None,
    shape: tuple[int, int],
    input_shape: tuple[int, int],
    valid_fraction: float,
    correction: float,
    net_before: float,
    net_after: float,
    longitude_flipped: bool,
    missing_pixel_count: int,
) -> fits.Header:
    nlat, nlon = shape
    header = fits.Header()
    header["CONTENT"] = "Level 1 standardized Carrington radial magnetic field"
    header["PRODLEV"] = (1, "Data product level")
    header["SRCNAME"] = (source_name.upper(), "Magnetogram source")
    header["SRCFILE"] = source_file.name
    header["SRCSHA"] = source_sha256
    if cr is not None:
        header["CAR_ROT"] = (int(cr), "Carrington rotation")
    header["BTYPE"] = ("Br", "Radial magnetic field")
    header["BUNIT"] = ("G", "Gauss; Mx/cm^2 is equivalent")
    header["TELESCOP"] = "PFSS-L1"
    header["INSTRUME"] = "PFSS-L1"
    header["CTYPE1"] = "CRLN-CEA"
    header["CTYPE2"] = "CRLT-CEA"
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"
    header["CRPIX1"] = 1.0
    header["CRPIX2"] = (nlat + 1.0) / 2.0
    header["CRVAL1"] = 0.0
    header["CRVAL2"] = 0.0
    header["CDELT1"] = 360.0 / float(nlon)
    header["CDELT2"] = 360.0 / (np.pi * float(nlat))
    header["PV2_1"] = 1.0
    header["LONPOLE"] = 0.0
    header["GRIDNX"] = (int(nlon), "Common-grid longitude cells")
    header["GRIDNY"] = (int(nlat), "Common-grid sine-latitude cells")
    header["SRCNX"] = (int(input_shape[1]), "Input longitude cells")
    header["SRCNY"] = (int(input_shape[0]), "Input latitude cells")
    header["REGRID"] = ("CEA-CONS", "Conservative CEA cell-overlap remap")
    header["FLUXBAL"] = (True, "Global equal-area flux balance applied")
    header["FLUXCOR"] = (float(correction), "Subtracted global mean Br [G]")
    header["NETFLX0"] = (float(net_before), "Net Br integral before [G sr]")
    header["NETFLX1"] = (float(net_after), "Net Br integral after [G sr]")
    header["VALIDFR"] = (float(valid_fraction), "Finite output pixel fraction")
    header["MISSPIX"] = (int(missing_pixel_count), "Pixels filled after conservative remap")
    header["NANFILL"] = ("LON-LAT", "Periodic longitude then latitude interpolation")
    header["LONFLIP"] = (bool(longitude_flipped), "Longitude axis flipped after WCS remap")
    for source_key, output_key in (
        ("TELESCOP", "SRCTEL"),
        ("INSTRUME", "SRCINST"),
        ("OBSERVAT", "SRCOBS"),
        ("ORIGIN", "SRCORG"),
    ):
        if source_header.get(source_key):
            header[output_key] = source_header[source_key]
    _copy_if_present(
        header,
        source_header,
        (
            "WAVELNTH",
            "WAVEUNIT",
        ),
    )
    observation_time, timesys = _normalized_observation_time(source_header)
    if observation_time is None and cr is not None:
        observation_time = _carrington_midpoint_time(cr)
        if observation_time is not None:
            header["DATESRC"] = "Carrington rotation midpoint"
    if observation_time is not None:
        header["DATE-OBS"] = observation_time
    if timesys is not None:
        header["TIMESYS"] = timesys
    header.add_history("Remapped to a common full-Sun Carrington CEA grid by cell-overlap area averaging.")
    header.add_history("Removed the global equal-area mean radial field to enforce zero net magnetic flux.")
    return header


def write_level1_png(path: Path, data: np.ndarray, source_name: str, cr: int | None, vabs: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    finite = data[np.isfinite(data)]
    if float(vabs) <= 0.0:
        vabs = float(np.nanpercentile(np.abs(finite), 99.0)) if finite.size else 1.0
    vabs = max(float(vabs), 1e-6)
    title_cr = f"CR{cr}" if cr is not None else "Carrington map"

    figure, axis = plt.subplots(figsize=(12, 4), constrained_layout=True)
    image = axis.imshow(
        data,
        origin="lower",
        extent=(0.0, 360.0, -90.0, 90.0),
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vabs,
        vmax=vabs,
    )
    axis.set_title(f"{title_cr} | {source_name.upper()} Level 1 standardized $B_r$")
    axis.set_xlabel("Carrington Longitude (deg)")
    axis.set_ylabel("Latitude (deg)")
    figure.colorbar(image, ax=axis, label="$B_r$ (G)")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def build_level1_product(
    input_fits: str | Path,
    output_dir: str | Path,
    source_name: str,
    cr: int | None = None,
    output_shape: tuple[int, int] = (360, 720),
    write_png: bool = True,
    vabs: float = 25.0,
    flip_longitude: bool = False,
    invalid_sentinel: float | None = None,
) -> Level1Product:
    started = time.perf_counter()
    input_path = Path(input_fits)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    data, source_header, hdu_index = read_first_2d_fits(input_path)
    invalid_pixel_count = 0
    if invalid_sentinel is not None:
        invalid = np.isclose(data, float(invalid_sentinel), rtol=0.0, atol=0.5)
        invalid_pixel_count = int(np.count_nonzero(invalid))
        data[invalid] = np.nan
    cr_value = infer_carrington_rotation(source_header, input_path, explicit_cr=cr)
    regridded = conservative_cea_regrid(data, source_header, output_shape)
    if flip_longitude:
        regridded = np.fliplr(regridded)
    filled, valid_mask, filled_pixel_count = fill_missing_values(regridded)
    balanced, correction, net_before, net_after = balance_flux_equal_area(filled)
    balanced_output = balanced.astype(np.float32)
    saved_cell_area_sr = 4.0 * np.pi / float(balanced_output.size)
    net_after = float(np.sum(balanced_output, dtype=np.float64) * saved_cell_area_sr)
    valid_fraction = float(np.count_nonzero(valid_mask) / valid_mask.size)
    source_sha256 = sha256_file(input_path)

    cr_label = f"CR{cr_value:04d}" if cr_value is not None else "CRunknown"
    source_label = re.sub(r"[^A-Za-z0-9]+", "_", source_name.upper()).strip("_")
    stem = f"{cr_label}_{source_label}_level1_standardized_br"
    fits_path = output_path / f"{stem}.fits"
    mask_path = output_path / f"{stem}_valid_mask.fits"
    png_path = output_path / f"{stem}.png" if write_png else None
    qc_path = output_path / f"{stem}_qc.json"

    header = build_level1_header(
        source_header=source_header,
        source_name=source_name,
        source_file=input_path,
        source_sha256=source_sha256,
        cr=cr_value,
        shape=balanced.shape,
        input_shape=data.shape,
        valid_fraction=valid_fraction,
        correction=correction,
        net_before=net_before,
        net_after=net_after,
        longitude_flipped=flip_longitude,
        missing_pixel_count=filled_pixel_count,
    )
    if invalid_sentinel is not None:
        header["INVAL"] = (float(invalid_sentinel), "Input no-data sentinel replaced by NaN")
        header["NINVAL"] = (invalid_pixel_count, "Input no-data sentinel pixel count")
    fits.PrimaryHDU(data=balanced_output, header=header).writeto(
        fits_path,
        overwrite=True,
        checksum=True,
    )
    mask_header = header.copy()
    mask_header["CONTENT"] = "Level 1 remapped-input validity mask"
    mask_header["BTYPE"] = "VALID"
    mask_header["BUNIT"] = "1"
    mask_header["COMMENT"] = "1=directly supported by remapped input; 0=filled Level 1 pixel"
    fits.PrimaryHDU(data=valid_mask.astype(np.uint8), header=mask_header).writeto(
        mask_path,
        overwrite=True,
        checksum=True,
    )

    if png_path is not None:
        write_level1_png(png_path, balanced, source_name, cr_value, vabs)

    product = Level1Product(
        fits_path=fits_path,
        mask_path=mask_path,
        png_path=png_path,
        qc_path=qc_path,
        source=source_name.upper(),
        cr=cr_value,
        input_shape=(int(data.shape[0]), int(data.shape[1])),
        output_shape=(int(balanced.shape[0]), int(balanced.shape[1])),
        valid_fraction=valid_fraction,
        filled_pixel_count=filled_pixel_count,
        flux_correction_g=correction,
        net_flux_before_g_sr=net_before,
        net_flux_after_g_sr=net_after,
    )
    qc = asdict(product)
    qc["fits_path"] = fits_path.name
    qc["mask_path"] = mask_path.name
    qc["png_path"] = png_path.name if png_path is not None else None
    qc["qc_path"] = qc_path.name
    qc["input_file"] = input_path.name
    qc["input_hdu_index"] = int(hdu_index)
    qc["input_sha256"] = source_sha256
    qc["output_sha256"] = sha256_file(fits_path)
    qc["mask_sha256"] = sha256_file(mask_path)
    qc["regrid_method"] = "periodic-longitude/full-sun-CEA conservative cell-overlap averaging"
    qc["flux_balance_method"] = "subtract finite-cell equal-area mean Br"
    qc["missing_fill_method"] = "periodic longitude interpolation, then latitude interpolation"
    qc["longitude_axis_flipped_after_regrid"] = bool(flip_longitude)
    qc["input_invalid_sentinel"] = float(invalid_sentinel) if invalid_sentinel is not None else None
    qc["input_invalid_pixel_count"] = invalid_pixel_count
    qc["processing_seconds"] = float(time.perf_counter() - started)
    with open(qc_path, "w", encoding="utf-8") as handle:
        json.dump(qc, handle, indent=2, ensure_ascii=False)

    print(
        f"[LEVEL1] {source_name.upper()} {cr_label}: {data.shape} -> {balanced.shape}; "
        f"flux correction={correction:.6e} G; net={net_before:.6e} -> {net_after:.6e} G sr"
    )
    print(f"[LEVEL1] FITS: {fits_path}")
    print(f"[LEVEL1] MASK: {mask_path}")
    if png_path is not None:
        print(f"[LEVEL1] PNG: {png_path}")
    print(f"[LEVEL1] QC: {qc_path}")
    return product
