# -*- coding: utf-8 -*-
"""
Generate both PFSS magnetic field-line VTK and photospheric sphere VTK.

This script merges the functional logic from:
  - hsoc_pfss_to_vtk2.py: CEA map -> PFSS -> magnetic field lines VTP
  - version3.py: CEA map -> spherical photospheric Br PolyData VTP

Example:
python hsoc_pfss_to_vtk_merged.py --map 2200_out\\out.fits --out_dir hsoc_vtk_merged
"""

import argparse
import os

import astropy.units as u
import numpy as np
import pfsspy
import pyvista as pv
import sunpy.map
from astropy.coordinates import SkyCoord
from astropy.io import fits

try:
    import streamtracer  # noqa: F401
    from pfsspy.tracing import FortranTracer as FastTracer

    HAS_FAST_TRACER = True
except ImportError:
    from pfsspy.tracing import PythonTracer as FastTracer

    HAS_FAST_TRACER = False


def log(msg):
    print(f"[INFO] {msg}")


def warn(msg):
    print(f"[WARN] {msg}")


# ---------- Shared FITS / CEA cleanup ----------
def read_first_2d_fits(fits_path):
    with fits.open(fits_path, memmap=False) as hdul:
        hdu = next((h for h in hdul if h.data is not None and getattr(h.data, "ndim", 0) == 2), None)
        if hdu is None:
            raise ValueError(f"No 2D image HDU found in FITS file: {fits_path}")
        data = np.array(hdu.data, dtype=np.float64)
        header = hdu.header.copy()
    return data, header


def fill_nans_periodic_lon(br2d):
    br = np.array(br2d, dtype=np.float64, copy=True)
    nlat, nlon = br.shape
    br[~np.isfinite(br)] = np.nan

    if not np.any(np.isnan(br)):
        return br

    for j in range(nlat):
        row = br[j, :]
        m = np.isfinite(row)
        if m.all():
            continue
        if not m.any():
            row[:] = 0.0
            br[j, :] = row
            continue

        xk = np.flatnonzero(m).astype(float)
        yk = row[m].astype(float)
        x_ext = np.concatenate([xk, xk + nlon])
        y_ext = np.concatenate([yk, yk])
        y_full = np.interp(np.arange(nlon, dtype=float), x_ext, y_ext)
        row[~m] = y_full[~m]
        br[j, :] = row

    br[~np.isfinite(br)] = 0.0
    return br


def load_synoptic_cea_map(fits_path):
    data, meta = read_first_2d_fits(fits_path)
    nlat, nlon = data.shape
    meta.update(
        {
            "CTYPE1": "CRLN-CEA",
            "CUNIT1": "deg",
            "CRPIX1": 1.0,
            "CRVAL1": 0.0,
            "CDELT1": 360.0 / nlon,
            "CTYPE2": "CRLT-CEA",
            "CUNIT2": "deg",
            "CRPIX2": 1.0,
            "CRVAL2": 90.0,
            "CDELT2": -(360.0 / (np.pi * nlat)),
            "PV2_1": 1.0,
            "LONPOLE": 0.0,
            "BUNIT": "G",
            "DATE-AVG": meta.get("DATE-AVG", "2025-01-01T00:00:00"),
            "DSUN_OBS": meta.get("DSUN_OBS", 1.496e11),
            "RSUN_REF": meta.get("RSUN_REF", 6.957e8),
            "HGLN_OBS": meta.get("HGLN_OBS", 0.0),
            "HGLT_OBS": meta.get("HGLT_OBS", 0.0),
            "CRLN_OBS": meta.get("CRLN_OBS", 0.0),
            "CRLT_OBS": meta.get("CRLT_OBS", 0.0),
        }
    )
    return sunpy.map.GenericMap(data, meta)


def normalize_map_to_cea(m_map):
    ny, nx = m_map.data.shape
    m_map.meta["CTYPE1"] = "CRLN-CEA"
    m_map.meta["CTYPE2"] = "CRLT-CEA"
    m_map.meta["CUNIT1"] = "deg"
    m_map.meta["CUNIT2"] = "deg"
    m_map.meta["CDELT1"] = 360.0 / float(nx)
    m_map.meta["CDELT2"] = 360.0 / (float(ny) * np.pi)
    m_map.meta["CRPIX1"] = 0.5
    m_map.meta["CRVAL1"] = 0.0
    m_map.meta["CRPIX2"] = (ny + 1) / 2.0
    m_map.meta["CRVAL2"] = 0.0
    m_map.meta["LONPOLE"] = 0.0
    m_map.meta.setdefault("BUNIT", "G")
    m_map.meta.setdefault("DATE-AVG", "2025-01-01T00:00:00")
    m_map.meta.setdefault("DSUN_OBS", 1.496e11)
    m_map.meta.setdefault("RSUN_REF", 6.957e8)
    m_map.meta.setdefault("RSUN_OBS", 6.957e8 / 1.496e11 * 206264.8)
    m_map.meta.setdefault("HGLN_OBS", 0.0)
    m_map.meta.setdefault("HGLT_OBS", 0.0)
    return m_map


def normalized_cea_header(header, data_shape):
    h = header.copy()
    ny, nx = data_shape
    h["CTYPE1"] = "CRLN-CEA"
    h["CTYPE2"] = "CRLT-CEA"
    h["CUNIT1"] = "deg"
    h["CUNIT2"] = "deg"
    h["CDELT1"] = 360.0 / float(nx)
    h["CDELT2"] = 360.0 / (float(ny) * np.pi)
    h["CRPIX1"] = 0.5
    h["CRVAL1"] = 0.0
    h["CRPIX2"] = (ny + 1) / 2.0
    h["CRVAL2"] = 0.0
    h["LONPOLE"] = 0.0
    h.setdefault("BUNIT", "G")
    h.setdefault("DATE-AVG", "2025-01-01T00:00:00")
    h.setdefault("DSUN_OBS", 1.496e11)
    h.setdefault("RSUN_REF", 6.957e8)
    h.setdefault("RSUN_OBS", 6.957e8 / 1.496e11 * 206264.8)
    h.setdefault("HGLN_OBS", 0.0)
    h.setdefault("HGLT_OBS", 0.0)
    return h


# ---------- Sphere VTK logic from version3.py ----------
def smooth_longitude_zero_band(br2d, thresh_abs=0.5, min_frac=0.95):
    br = np.array(br2d, dtype=float, copy=True)
    if br.ndim != 2:
        return br

    nlat, nlon = br.shape
    if nlon < 4:
        return br

    small = np.abs(br) < thresh_abs
    frac_small = np.sum(small, axis=0) / float(nlat)
    bad = frac_small > min_frac

    if not np.any(bad):
        print("[ZeroBand] No obvious near-zero longitude band detected.")
        return br

    print(f"[ZeroBand] Detected {np.count_nonzero(bad)} suspicious near-zero longitude columns.")
    idx = np.where(bad)[0]
    segments = []
    start = idx[0]
    prev = idx[0]
    for k in idx[1:]:
        if k == prev + 1:
            prev = k
        else:
            segments.append((start, prev))
            start = prev = k
    segments.append((start, prev))
    print(f"[ZeroBand] Continuous bad segments: {len(segments)}, details: {segments}")

    for a, b in segments:
        left = (a - 1) % nlon
        right = (b + 1) % nlon
        width = b - a + 1
        left_vals = br[:, left][:, None]
        right_vals = br[:, right][:, None]
        if width == 1:
            t_list = np.array([0.5])
        else:
            t_list = np.linspace(0.0, 1.0, width + 2)[1:-1]
        interp = np.concatenate([left_vals * (1.0 - t) + right_vals * t for t in t_list], axis=1)
        br[:, a : b + 1] = interp

    return br


def correct_br_map(original_map):
    br_original = original_map.data.astype(float)
    ny, nx = br_original.shape

    lon = (
        (np.arange(nx) - (original_map.meta["CRPIX1"] - 1))
        * original_map.meta["CDELT1"]
        + original_map.meta["CRVAL1"]
    )
    lat = (
        (np.arange(ny) - (original_map.meta["CRPIX2"] - 1))
        * original_map.meta["CDELT2"]
        + original_map.meta["CRVAL2"]
    )

    lon_grid, lat_grid = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    lon_step = np.deg2rad(original_map.meta["CDELT1"])
    lat_step = np.deg2rad(original_map.meta["CDELT2"])
    pixel_area = np.cos(lat_grid) * lat_step * lon_step

    delta_b_before = np.nansum(br_original * pixel_area)
    correction = delta_b_before / (4.0 * np.pi)
    br_corrected = br_original - correction
    delta_b_after = np.nansum(br_corrected * pixel_area)

    meta_new = original_map.meta.copy()
    meta_new.setdefault("BUNIT", "G")
    corrected_map = sunpy.map.Map((br_corrected, meta_new))

    print(f"[FluxBalance] before net flux (G sr): {delta_b_before:.6e}")
    print(f"[FluxBalance] subtract per pixel (G): {correction:.6e}")
    print(f"[FluxBalance] after net flux (~0): {delta_b_after:.6e}")
    return corrected_map


def map_to_sphere_polydata(br_map, radius=1.0, zero_band_thresh=0.5, zero_band_min_frac=0.95):
    data = np.array(br_map.data, dtype=float)
    nlat, nlon = data.shape

    print(f"[Sphere] input size: nlat={nlat}, nlon={nlon}")
    print(
        "[Sphere] first/last lon column mean |Br|: "
        f"col0={np.nanmean(np.abs(data[:, 0])):.3g}, "
        f"col-1={np.nanmean(np.abs(data[:, -1])):.3g}"
    )

    data = fill_nans_periodic_lon(data)
    data = smooth_longitude_zero_band(data, thresh_abs=zero_band_thresh, min_frac=zero_band_min_frac)

    nlat, nlon = data.shape
    lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
    phi = np.linspace(0, 2 * np.pi, nlon, endpoint=False)
    lat_grid, phi_grid = np.meshgrid(lat, phi, indexing="ij")

    x = radius * np.cos(lat_grid) * np.cos(phi_grid)
    y = radius * np.cos(lat_grid) * np.sin(phi_grid)
    z = radius * np.sin(lat_grid)

    points = np.column_stack([x.ravel(order="C"), y.ravel(order="C"), z.ravel(order="C")])

    faces = []
    for j in range(nlat - 1):
        for i in range(nlon):
            i_next = (i + 1) % nlon
            p0 = j * nlon + i
            p1 = j * nlon + i_next
            p2 = (j + 1) * nlon + i_next
            p3 = (j + 1) * nlon + i
            faces.extend([4, p0, p1, p2, p3])

    poly = pv.PolyData(points, np.array(faces, dtype=np.int64))
    br_phys = data.astype(np.float32).ravel(order="C")
    poly["B_r"] = br_phys
    poly["B_r_abs"] = np.abs(br_phys)
    poly["B_r_log"] = np.log10(np.abs(br_phys) + 1e-6)
    return poly


def run_sphere_vtk(
    map_path,
    out_dir,
    sphere_radius=1.0,
    balance_flux=True,
    smooth_zero_band=True,
    zero_band_thresh=0.5,
    zero_band_min_frac=0.95,
):
    log("Sphere VTK: reading and normalizing CEA FITS map...")
    data, header = read_first_2d_fits(map_path)
    header = normalized_cea_header(header, data.shape)
    sphere_map = sunpy.map.Map((data, header))
    sphere_map = normalize_map_to_cea(sphere_map)
    log("Sphere VTK: FITS map loaded and WCS normalized.")

    if balance_flux:
        sphere_map = correct_br_map(sphere_map)
        log("Sphere VTK: flux balance correction done.")

    if not smooth_zero_band:
        zero_band_min_frac = 2.0

    poly = map_to_sphere_polydata(
        sphere_map,
        radius=sphere_radius,
        zero_band_thresh=zero_band_thresh,
        zero_band_min_frac=zero_band_min_frac,
    )

    stem = os.path.splitext(os.path.basename(map_path))[0]
    out_path = os.path.join(out_dir, f"{stem}_true_photosphere_br_sphere_poly.vtp")
    poly.save(out_path)
    log(f"[SAVE] Sphere VTK saved to: {out_path}")
    log("Sphere point_data: B_r / B_r_abs / B_r_log")
    return out_path


# ---------- PFSS field-line VTK logic from hsoc_pfss_to_vtk2.py ----------
def make_tracer(max_steps=None):
    if max_steps is None:
        return FastTracer()
    ms = int(max_steps)
    try:
        return FastTracer(max_steps=ms)
    except TypeError:
        tr = FastTracer()
        if hasattr(tr, "max_steps"):
            try:
                tr.max_steps = ms
            except Exception:
                warn("Failed to set tracer.max_steps; using library default.")
        else:
            warn("This pfsspy tracer does not expose max_steps; using library default.")
        return tr


def make_pfss_compatible_map_for_cea(m):
    br_pfss = np.flipud(np.array(m.data, dtype=float))
    h = dict(m.meta)
    nlat = br_pfss.shape[0]
    h.update({"CRVAL2": -90.0, "CDELT2": (360.0 / (np.pi * nlat))})
    return sunpy.map.GenericMap(br_pfss, h)


def _uniform_area_lonlat(n, lat_max_deg=85.0, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    lon = rng.random(n) * 360.0
    s0 = np.sin(np.deg2rad(-lat_max_deg))
    s1 = np.sin(np.deg2rad(lat_max_deg))
    s = rng.random(n) * (s1 - s0) + s0
    lat = np.rad2deg(np.arcsin(np.clip(s, -1.0, 1.0)))
    return lon, lat


def _weighted_br_lonlat(br_map, n, lat_max_deg=85.0, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    br = np.abs(np.array(br_map, dtype=float))
    br[~np.isfinite(br)] = 0.0
    nlat, nlon = br.shape

    row_s = -1.0 + 2.0 * ((np.arange(nlat) + 0.5) / nlat)
    row_lat = np.rad2deg(np.arcsin(np.clip(row_s, -1.0, 1.0)))
    row_taper = np.clip(1.0 - (np.abs(row_lat) / max(1e-6, lat_max_deg)) ** 2, 0.0, 1.0)
    row_taper = 0.05 + 0.95 * row_taper

    p99 = np.nanpercentile(br, 99.0) if np.any(br > 0) else 1.0
    w = np.clip(br, 0.0, p99) ** 0.7
    w *= row_taper[:, None]
    flat = w.ravel()
    if np.sum(flat) <= 0:
        return _uniform_area_lonlat(n, lat_max_deg=lat_max_deg, rng=rng)

    flat = flat / np.sum(flat)
    idx = rng.choice(flat.size, size=n, replace=True, p=flat)
    i = idx // nlon
    j = idx % nlon

    lon = ((j + rng.random(n)) / nlon) * 360.0
    s = -1.0 + 2.0 * ((i + rng.random(n)) / nlat)
    lat = np.rad2deg(np.arcsin(np.clip(s, -1.0, 1.0)))
    lat = np.clip(lat, -lat_max_deg, lat_max_deg)
    return lon, lat


def make_seed_points(n_seeds=1000, mode="grid", frame=None, br_map=None):
    rng = np.random.default_rng()
    if mode == "grid":
        nlon = int(np.sqrt(n_seeds) * 2)
        nlat = max(2, int(np.sqrt(n_seeds)))
        lon, lat = np.meshgrid(
            np.linspace(0.0, 360.0, nlon, endpoint=False),
            np.linspace(-80.0, 80.0, nlat),
        )
        lon, lat = lon.ravel(), lat.ravel()
    elif mode == "balanced":
        n_uniform = int(0.6 * n_seeds)
        n_weighted = max(0, n_seeds - n_uniform)
        lon_u, lat_u = _uniform_area_lonlat(n_uniform, lat_max_deg=85.0, rng=rng)
        if br_map is None:
            lon_w, lat_w = _uniform_area_lonlat(n_weighted, lat_max_deg=85.0, rng=rng)
        else:
            lon_w, lat_w = _weighted_br_lonlat(br_map, n_weighted, lat_max_deg=85.0, rng=rng)
        lon = np.concatenate([lon_u, lon_w])
        lat = np.concatenate([lat_u, lat_w])
    else:
        lon, lat = _uniform_area_lonlat(n_seeds, lat_max_deg=80.0, rng=rng)
    return SkyCoord(lon=lon * u.deg, lat=lat * u.deg, radius=1.0 * u.solRad, frame=frame)


def apply_polar_stretch(xyz, polarity, stretch_max=0.0, lat0_deg=45.0, power=1.5, open_only=True):
    if stretch_max <= 0.0:
        return xyz
    if open_only and polarity == 0:
        return xyz

    r = np.linalg.norm(xyz, axis=1)
    if not np.any(r > 0):
        return xyz

    lat0_deg = float(np.clip(lat0_deg, 0.0, 89.9))
    z_over_r = np.clip(xyz[:, 2] / np.where(r > 0, r, 1.0), -1.0, 1.0)
    lat_deg = np.rad2deg(np.arcsin(z_over_r))

    lat_w = np.clip((np.abs(lat_deg) - lat0_deg) / (90.0 - lat0_deg), 0.0, 1.0)
    lat_w = lat_w ** max(0.1, float(power))

    rmax = np.nanmax(r)
    if not np.isfinite(rmax) or rmax <= 1.0 + 1e-10:
        radial_w = np.ones_like(r)
    else:
        radial_w = np.clip((r - 1.0) / (rmax - 1.0), 0.0, 1.0)

    scale = 1.0 + float(stretch_max) * lat_w * radial_w
    return xyz * scale[:, None]


def fieldlines_to_polydata(
    field_lines,
    rss=2.5,
    keep_ambiguous=False,
    polar_stretch_max=0.0,
    polar_stretch_lat0=45.0,
    polar_stretch_power=1.5,
):
    def _line_polarity_sign(fl, r_arr):
        p = getattr(fl, "polarity", 0.0)
        try:
            p = float(p)
        except Exception:
            p = 0.0
        if not np.isclose(p, 0.0):
            return int(np.sign(p))

        br = getattr(fl, "br", None)
        if br is None:
            return 0
        arr = np.asarray(br, dtype=float)
        m = np.isfinite(arr)
        if np.sum(m) == 0:
            return 0
        arr_valid = arr[m]

        if arr.size == r_arr.size:
            idx = int(np.argmin(np.abs(r_arr - 1.0)))
            p = float(arr[idx])
            if not np.isclose(p, 0.0):
                return int(np.sign(p))
            i0 = int(np.argmin(r_arr))
            p = float(arr[i0])
            if not np.isclose(p, 0.0):
                return int(np.sign(p))

        k = int(np.argmax(np.abs(arr_valid)))
        return int(np.sign(arr_valid[k]))

    def _line_class(fl, pol_sign, r_arr):
        photo_tol = 3e-2
        rss_tol = 2e-2
        r0 = float(r_arr[0])
        r1 = float(r_arr[-1])
        rmax = float(np.nanmax(r_arr))

        hit_ss = (r0 >= float(rss) - rss_tol) or (r1 >= float(rss) - rss_tol)
        if hit_ss:
            if pol_sign > 0:
                return 1
            if pol_sign < 0:
                return -1
            return 1

        hit_photo_0 = r0 <= 1.0 + photo_tol
        hit_photo_1 = r1 <= 1.0 + photo_tol
        if hit_photo_0 and hit_photo_1 and (rmax < float(rss) - rss_tol):
            return 0

        v = getattr(fl, "is_open", None)
        if v is not None:
            try:
                if bool(v):
                    return 1 if pol_sign >= 0 else -1
                return 0
            except Exception:
                pass
        v = getattr(fl, "is_closed", None)
        if v is not None:
            try:
                if bool(v):
                    return 0
                return 1 if pol_sign >= 0 else -1
            except Exception:
                pass
        return 2

    points_list = []
    lines_list = []
    colors_list = []
    line_class_list = []
    line_pol_list = []
    line_r0_list = []
    line_r1_list = []
    line_rmax_list = []
    pid = 0
    n_closed = n_open_pos = n_open_neg = 0
    n_ambiguous = n_ambiguous_kept = 0
    n_open_pos_north = n_open_pos_south = 0
    n_open_neg_north = n_open_neg_south = 0

    color_closed = np.array([255, 255, 255], dtype=np.uint8)
    color_open_pos = np.array([255, 0, 0], dtype=np.uint8)
    color_open_neg = np.array([0, 0, 255], dtype=np.uint8)
    color_ambig = np.array([180, 180, 180], dtype=np.uint8)

    for fl in field_lines:
        coords = getattr(fl, "coords", getattr(fl, "_coords", None))
        if coords is None:
            continue

        cart = coords.cartesian
        x = cart.x.to_value(u.solRad)
        y = cart.y.to_value(u.solRad)
        z = cart.z.to_value(u.solRad)
        n = x.size
        if n < 2:
            continue

        r = np.sqrt(x * x + y * y + z * z)
        pol = _line_polarity_sign(fl, r)
        cls = _line_class(fl, pol, r)
        if cls == 2:
            n_ambiguous += 1
            if not keep_ambiguous:
                continue
            n_ambiguous_kept += 1

        is_open = cls != 0
        xyz = np.column_stack((x, y, z))
        xyz = apply_polar_stretch(
            xyz,
            polarity=pol if is_open else 0,
            stretch_max=polar_stretch_max,
            lat0_deg=polar_stretch_lat0,
            power=polar_stretch_power,
            open_only=True,
        )
        points_list.append(xyz)
        lines_list.append(np.concatenate([[n], np.arange(pid, pid + n, dtype=np.int64)]))
        pid += n

        if cls == 0:
            color = color_closed
            n_closed += 1
        elif cls == 2:
            color = color_ambig
        elif cls > 0:
            color = color_open_pos
            n_open_pos += 1
            i_fp = int(np.argmin(r))
            lat_fp = np.rad2deg(np.arcsin(np.clip(z[i_fp] / max(r[i_fp], 1e-12), -1.0, 1.0)))
            if lat_fp >= 0:
                n_open_pos_north += 1
            else:
                n_open_pos_south += 1
        elif cls < 0:
            color = color_open_neg
            n_open_neg += 1
            i_fp = int(np.argmin(r))
            lat_fp = np.rad2deg(np.arcsin(np.clip(z[i_fp] / max(r[i_fp], 1e-12), -1.0, 1.0)))
            if lat_fp >= 0:
                n_open_neg_north += 1
            else:
                n_open_neg_south += 1
        else:
            color = color_closed
            n_closed += 1

        colors_list.append(np.tile(color, (n, 1)))
        line_class_list.append(int(cls))
        line_pol_list.append(int(pol))
        line_r0_list.append(float(r[0]))
        line_r1_list.append(float(r[-1]))
        line_rmax_list.append(float(np.nanmax(r)))

    if not points_list:
        warn("No valid field lines were generated.")
        return pv.PolyData()

    poly = pv.PolyData()
    poly.points = np.vstack(points_list)
    poly.lines = np.hstack(lines_list).astype(np.int64)
    poly.point_data["Colors"] = np.vstack(colors_list)
    poly.cell_data["line_class"] = np.asarray(line_class_list, dtype=np.int8)
    poly.cell_data["polarity_sign"] = np.asarray(line_pol_list, dtype=np.int8)
    poly.cell_data["r0"] = np.asarray(line_r0_list, dtype=np.float32)
    poly.cell_data["r1"] = np.asarray(line_r1_list, dtype=np.float32)
    poly.cell_data["rmax"] = np.asarray(line_rmax_list, dtype=np.float32)
    poly.set_active_scalars("Colors")

    log(
        f"Color classes -> closed(white): {n_closed}, "
        f"open+(red): {n_open_pos}, open-(blue): {n_open_neg}, "
        f"ambiguous(gray): {n_ambiguous_kept}"
    )
    if n_ambiguous > 0 and not keep_ambiguous:
        warn(f"Excluded {n_ambiguous} ambiguous lines.")
    log(
        "Open-footpoint hemispheres -> "
        f"red(N/S): {n_open_pos_north}/{n_open_pos_south}, "
        f"blue(N/S): {n_open_neg_north}/{n_open_neg_south}"
    )
    return poly


def run_field_lines_vtk(
    map_path,
    out_dir,
    nrho,
    rss,
    nseeds,
    seed_mode,
    max_steps,
    keep_ambiguous,
    polar_stretch_max,
    polar_stretch_lat0,
    polar_stretch_power,
):
    stem = os.path.splitext(os.path.basename(map_path))[0]

    log("Field-line VTK: reading and cleaning magnetic map...")
    m = load_synoptic_cea_map(map_path)
    br = np.array(m.data, dtype=np.float64)
    if not np.isfinite(br).all():
        br = fill_nans_periodic_lon(br)
        m = sunpy.map.GenericMap(br, m.meta)

    log("Field-line VTK: calculating PFSS...")
    m_pfss = make_pfss_compatible_map_for_cea(m)
    pfss_out = pfsspy.pfss(pfsspy.Input(m_pfss, int(nrho), float(rss)))

    log("Field-line VTK: tracing field lines...")
    if not HAS_FAST_TRACER:
        warn("streamtracer not found; using PythonTracer, which can be slow.")
    tracer = make_tracer(max_steps=max_steps)
    if max_steps is not None:
        log(f"Tracer max_steps set to: {int(max_steps)}")

    seeds = make_seed_points(nseeds, seed_mode, pfss_out.coordinate_frame, br_map=m_pfss.data)
    if seed_mode == "balanced":
        log("Using balanced seeds: mixed area-uniform + weak |Br|-weighted sampling.")
    field_lines = tracer.trace(seeds, pfss_out)
    log(f"Total field lines traced: {len(field_lines)}")

    log("Field-line VTK: converting traced lines to PolyData...")
    if polar_stretch_max > 0:
        log(
            "Polar stretch ON: "
            f"max={polar_stretch_max}, lat0={polar_stretch_lat0} deg, power={polar_stretch_power}"
        )
    fl_poly = fieldlines_to_polydata(
        field_lines,
        rss=rss,
        keep_ambiguous=keep_ambiguous,
        polar_stretch_max=polar_stretch_max,
        polar_stretch_lat0=polar_stretch_lat0,
        polar_stretch_power=polar_stretch_power,
    )
    log(f"Valid exported lines: {fl_poly.n_cells}")

    out_file = os.path.join(out_dir, f"{stem}_field_lines_only.vtp")
    fl_poly.save(out_file)
    log(f"[SAVE] Field lines saved to: {out_file}")
    log("Field-line point_data: Colors; cell_data: line_class / polarity_sign / r0 / r1 / rmax")
    return out_file


# ---------- Combined command line ----------
def run_all(args):
    os.makedirs(args.out_dir, exist_ok=True)

    outputs = []
    if not args.skip_sphere:
        outputs.append(
            run_sphere_vtk(
                args.map,
                args.out_dir,
                sphere_radius=args.sphere_radius,
                balance_flux=not args.no_balance_flux,
                smooth_zero_band=not args.no_smooth_zero_band,
                zero_band_thresh=args.zero_band_thresh,
                zero_band_min_frac=args.zero_band_min_frac,
            )
        )

    if not args.skip_field_lines:
        outputs.append(
            run_field_lines_vtk(
                args.map,
                args.out_dir,
                args.nrho,
                args.rss,
                args.nseeds,
                args.seed_mode,
                args.max_steps,
                args.keep_ambiguous,
                args.polar_stretch_max,
                args.polar_stretch_lat0,
                args.polar_stretch_power,
            )
        )

    log("All requested VTK outputs finished:")
    for path in outputs:
        log(f"  {path}")
    return outputs


def build_parser():
    ap = argparse.ArgumentParser(
        description="Input one CEA FITS magnetic map and generate both sphere VTK and PFSS field-line VTK."
    )
    ap.add_argument("--map", type=str, required=True, help="Input CEA FITS magnetic map.")
    ap.add_argument("--out_dir", type=str, default="./hsoc_vtk_merged", help="Output directory.")

    ap.add_argument("--skip_sphere", action="store_true", help="Do not generate the photospheric sphere VTK.")
    ap.add_argument("--sphere_radius", type=float, default=1.0, help="Sphere radius in Rsun.")
    ap.add_argument("--no_balance_flux", action="store_true", help="Disable net-flux balance correction for sphere VTK.")
    ap.add_argument("--no_smooth_zero_band", action="store_true", help="Disable near-zero longitude band smoothing.")
    ap.add_argument("--zero_band_thresh", type=float, default=0.5, help="Near-zero longitude band threshold in Gauss.")
    ap.add_argument("--zero_band_min_frac", type=float, default=0.95, help="Minimum bad-pixel fraction for zero-band detection.")

    ap.add_argument("--skip_field_lines", action="store_true", help="Do not generate PFSS field-line VTK.")
    ap.add_argument("--nrho", type=int, default=40, help="PFSS radial grid points.")
    ap.add_argument("--rss", type=float, default=2.5, help="Source surface radius in Rsun.")
    ap.add_argument("--nseeds", type=int, default=1200, help="Number of field-line seed points.")
    ap.add_argument("--seed_mode", type=str, default="balanced", choices=["grid", "random", "balanced"])
    ap.add_argument("--max_steps", type=int, default=6000, help="Field-line tracing max steps.")
    ap.add_argument("--keep_ambiguous", action="store_true", help="Keep tracing-incomplete lines, colored gray.")
    ap.add_argument("--polar_stretch_max", type=float, default=0.0, help="Max extra stretch near poles; 0 disables.")
    ap.add_argument("--polar_stretch_lat0", type=float, default=45.0, help="Latitude threshold for stretch weighting.")
    ap.add_argument("--polar_stretch_power", type=float, default=1.5, help="Latitude decay power for stretch weighting.")
    return ap


def main():
    args = build_parser().parse_args()
    run_all(args)


if __name__ == "__main__":
    main()
