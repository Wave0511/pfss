# -*- coding: utf-8 -*-
"""
HSOC CEA map -> PFSS -> export VTK field lines with custom RGB colors.
Tip: install streamtracer for faster tracing.
Example:
python hsoc_pfss_to_vtk2.py --map 2200_out\\out.fits --out_dir hsoc_vtk_out1 --nrho 45 --rss 2.5 --nseeds 1200 --seed_mode balanced --polar_stretch_max 0

"""
import os
import argparse
import numpy as np

import astropy.units as u
from astropy.io import fits
from astropy.coordinates import SkyCoord
from sunpy.coordinates import frames
import sunpy.map

import pfsspy

# 灏濊瘯瀵煎叆楂橀€熻拷韪櫒
try:
    import streamtracer
    from pfsspy.tracing import FortranTracer as FastTracer
    HAS_FAST_TRACER = True
except ImportError:
    from pfsspy.tracing import PythonTracer as FastTracer
    HAS_FAST_TRACER = False

import pyvista as pv

def log(msg): print(f"[INFO] {msg}")
def warn(msg): print(f"[WARN] {msg}")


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

# ---------- 鏁版嵁娓呮礂涓庤鑼冨寲 ----------
def fill_nans_periodic_lon(br: np.ndarray) -> np.ndarray:
    br = np.array(br, dtype=np.float64, copy=True)
    nlat, nlon = br.shape
    br[~np.isfinite(br)] = np.nan
    if not np.any(np.isnan(br)): return br
    for i in range(nlat):
        row = br[i, :]
        m = np.isfinite(row)
        if m.all(): continue
        if not m.any():
            row[:] = 0.0
            br[i, :] = row
            continue
        xk, yk = np.flatnonzero(m).astype(float), row[m].astype(float)
        x_ext, y_ext = np.concatenate([xk, xk + nlon]), np.concatenate([yk, yk])
        y_full = np.interp(np.arange(nlon, dtype=float), x_ext, y_ext)
        row[~m] = y_full[~m]
        br[i, :] = row
    br[~np.isfinite(br)] = 0.0
    return br

def load_synoptic_cea_map(fits_path: str) -> "sunpy.map.GenericMap":
    with fits.open(fits_path, memmap=False) as hdul:
        hdu = next((h for h in hdul if h.data is not None and getattr(h.data, "ndim", 0) == 2), None)
        data = np.array(hdu.data, dtype=np.float64)
        meta = dict(hdu.header)

    nlat, nlon = data.shape
    meta.update({
        "CTYPE1": "CRLN-CEA", "CUNIT1": "deg", "CRPIX1": 1.0, "CRVAL1": 0.0, "CDELT1": 360.0 / nlon,
        "CTYPE2": "CRLT-CEA", "CUNIT2": "deg", "CRPIX2": 1.0, "CRVAL2": 90.0, "CDELT2": -(360.0 / (np.pi * nlat)),
        "PV2_1": 1.0, "LONPOLE": 0.0, "BUNIT": "G",
        "DATE-AVG": "2025-01-01T00:00:00", "DSUN_OBS": 1.496e11, "RSUN_REF": 6.957e8,
        "HGLN_OBS": 0.0, "HGLT_OBS": 0.0, "CRLN_OBS": 0.0, "CRLT_OBS": 0.0
    })
    return sunpy.map.GenericMap(data, meta)

def make_pfss_compatible_map_for_cea(m: "sunpy.map.GenericMap") -> "sunpy.map.GenericMap":
    br_pfss = np.flipud(np.array(m.data, dtype=float))
    h = dict(m.meta)
    
    # 淇鐐癸細鐩存帴浠庢暟缁勫舰鐘朵腑鑾峰彇绾害缃戞牸鏁?nlat锛屾渶瀹夊叏
    nlat = br_pfss.shape[0] 
    
    h.update({"CRVAL2": -90.0, "CDELT2": (360.0 / (np.pi * nlat))})
    return sunpy.map.GenericMap(br_pfss, h)

# ---------- 绉嶅瓙鐐圭敓鎴?----------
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
        nlon, nlat = int(np.sqrt(n_seeds) * 2), max(2, int(np.sqrt(n_seeds)))
        LON, LAT = np.meshgrid(np.linspace(0.0, 360.0, nlon, endpoint=False), np.linspace(-80.0, 80.0, nlat))
        LON, LAT = LON.ravel(), LAT.ravel()
    elif mode == "balanced":
        n_uniform = int(0.6 * n_seeds)
        n_weighted = max(0, n_seeds - n_uniform)
        lon_u, lat_u = _uniform_area_lonlat(n_uniform, lat_max_deg=85.0, rng=rng)
        if br_map is None:
            lon_w, lat_w = _uniform_area_lonlat(n_weighted, lat_max_deg=85.0, rng=rng)
        else:
            lon_w, lat_w = _weighted_br_lonlat(br_map, n_weighted, lat_max_deg=85.0, rng=rng)
        LON = np.concatenate([lon_u, lon_w])
        LAT = np.concatenate([lat_u, lat_w])
    else:
        LON, LAT = _uniform_area_lonlat(n_seeds, lat_max_deg=80.0, rng=rng)
    return SkyCoord(lon=LON * u.deg, lat=LAT * u.deg, radius=1.0 * u.solRad, frame=frame)

# ---------- 纾佸満绾胯浆 VTK (鍚嚜瀹氫箟棰滆壊鍒嗛厤) ----------
def apply_polar_stretch(
    xyz: np.ndarray,
    polarity: int,
    stretch_max: float = 0.0,
    lat0_deg: float = 45.0,
    power: float = 1.5,
    open_only: bool = True,
) -> np.ndarray:
    # Stretch mostly at high latitude and mostly away from the solar surface.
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
        # For open lines, polarity should be determined by the photospheric
        # footpoint (r ~ 1 Rs), not by an arbitrary interior sample.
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

        # Best effort: use sample nearest to r=1 Rs if array lengths match.
        if arr.size == r_arr.size:
            idx = int(np.argmin(np.abs(r_arr - 1.0)))
            p = float(arr[idx])
            if not np.isclose(p, 0.0):
                return int(np.sign(p))
            # fallback to endpoint closest to photosphere
            i0 = int(np.argmin(r_arr))
            p = float(arr[i0])
            if not np.isclose(p, 0.0):
                return int(np.sign(p))

        # Last fallback: strongest finite Br sample.
        k = int(np.argmax(np.abs(arr_valid)))
        return int(np.sign(arr_valid[k]))

    def _line_class(fl, pol_sign, r_arr):
        """
        Return:
          0  -> closed
          +1 -> open positive
          -1 -> open negative
          2  -> ambiguous (did not end on photosphere nor source surface)
        """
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

        # Strict closed criterion: both ends return to photosphere.
        hit_photo_0 = (r0 <= 1.0 + photo_tol)
        hit_photo_1 = (r1 <= 1.0 + photo_tol)
        if hit_photo_0 and hit_photo_1 and (rmax < float(rss) - rss_tol):
            return 0

        # Fallback to explicit pfsspy flags.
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

        # Conservative fallback: tracing likely incomplete.
        return 2

    points_list, lines_list, colors_list = [], [], []
    line_class_list, line_pol_list, line_r0_list, line_r1_list, line_rmax_list = [], [], [], [], []
    pid = 0
    n_closed = 0
    n_open_pos = 0
    n_open_neg = 0
    n_ambiguous = 0
    n_ambiguous_kept = 0
    n_open_pos_north = 0
    n_open_pos_south = 0
    n_open_neg_north = 0
    n_open_neg_south = 0
    
    # 棰勫畾涔夐鑹?(R, G, B) - 鏁版嵁绫诲瀷蹇呴』鏄?uint8
    COLOR_CLOSED = np.array([255, 255, 255], dtype=np.uint8)     # 闂悎纾佸姏绾匡細缁胯壊
    COLOR_OPEN_POS = np.array([255, 0, 0], dtype=np.uint8)   # 寮€鏀炬鏋侊細绾㈣壊
    COLOR_OPEN_NEG = np.array([0, 0, 255], dtype=np.uint8)   # 寮€鏀捐礋鏋侊細钃濊壊
    COLOR_AMBIG = np.array([180, 180, 180], dtype=np.uint8)  # Tracing-incomplete/ambiguous

    for fl in field_lines:
        coords = getattr(fl, "coords", getattr(fl, "_coords", None))
        if coords is None: continue
        
        cart = coords.cartesian
        # Force a consistent length unit for both geometry tests and VTK export.
        x = cart.x.to_value(u.solRad)
        y = cart.y.to_value(u.solRad)
        z = cart.z.to_value(u.solRad)

        n = x.size
        if n < 2: continue
        
        r = np.sqrt(x * x + y * y + z * z)
        pol = _line_polarity_sign(fl, r)
        cls = _line_class(fl, pol, r)  # 0=closed, +1=open+, -1=open-, 2=ambiguous
        if cls == 2:
            n_ambiguous += 1
            if not keep_ambiguous:
                continue
            n_ambiguous_kept += 1
        is_open = cls != 0
        pol_for_stretch = pol if is_open else 0
        xyz = np.column_stack((x, y, z))
        xyz = apply_polar_stretch(
            xyz,
            polarity=pol_for_stretch,
            stretch_max=polar_stretch_max,
            lat0_deg=polar_stretch_lat0,
            power=polar_stretch_power,
            open_only=True,
        )
        points_list.append(xyz)
        lines_list.append(np.concatenate([[n], np.arange(pid, pid + n, dtype=np.int64)]))
        pid += n
        
        # 鍒ゆ柇鏋佹€у苟璧嬩簣鍏蜂綋棰滆壊
        if cls == 0:
            c = COLOR_CLOSED
            n_closed += 1
        elif cls == 2:
            c = COLOR_AMBIG
        elif cls > 0:
            c = COLOR_OPEN_POS
            n_open_pos += 1
            i_fp = int(np.argmin(r))
            lat_fp = np.rad2deg(np.arcsin(np.clip(z[i_fp] / max(r[i_fp], 1e-12), -1.0, 1.0)))
            if lat_fp >= 0:
                n_open_pos_north += 1
            else:
                n_open_pos_south += 1
        elif cls < 0:
            c = COLOR_OPEN_NEG
            n_open_neg += 1
            i_fp = int(np.argmin(r))
            lat_fp = np.rad2deg(np.arcsin(np.clip(z[i_fp] / max(r[i_fp], 1e-12), -1.0, 1.0)))
            if lat_fp >= 0:
                n_open_neg_north += 1
            else:
                n_open_neg_south += 1
        else:
            c = COLOR_CLOSED
            n_closed += 1
             
        # 涓鸿繖鏉＄嚎涓婄殑鎵€鏈夌偣閾轰笂鐩稿悓鐨勯鑹?
        colors_list.append(np.tile(c, (n, 1)))
        line_class_list.append(int(cls))
        line_pol_list.append(int(pol))
        line_r0_list.append(float(r[0]))
        line_r1_list.append(float(r[-1]))
        line_rmax_list.append(float(np.nanmax(r)))

    if not points_list:
        warn("娌℃湁鏈夋晥纾佸姏绾胯鐢熸垚")
        return pv.PolyData()

    poly = pv.PolyData()
    poly.points = np.vstack(points_list)
    poly.lines = np.hstack(lines_list).astype(np.int64)
    
    # 鍐欏叆棰滆壊鏁扮粍锛屽苟灏嗗悕绉板懡鍚嶄负 "Colors"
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
        warn(f"Excluded {n_ambiguous} ambiguous lines (tracing ended away from photosphere/source surface).")
    log(
        "Open-footpoint hemispheres -> "
        f"red(N/S): {n_open_pos_north}/{n_open_pos_south}, "
        f"blue(N/S): {n_open_neg_north}/{n_open_neg_south}"
    )

    return poly

# ---------- 涓绘帶娴佺▼ ----------
def run(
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
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(map_path))[0]

    log("1. 璇诲彇骞舵竻娲楃鍥?..")
    m = load_synoptic_cea_map(map_path)
    br = np.array(m.data, dtype=np.float64)
    if not np.isfinite(br).all():
        br = fill_nans_periodic_lon(br)
        m = sunpy.map.GenericMap(br, m.meta)

    log("2. 璁＄畻 PFSS 鍦?..")
    m_pfss = make_pfss_compatible_map_for_cea(m)
    pfss_out = pfsspy.pfss(pfsspy.Input(m_pfss, int(nrho), float(rss)))

    log("3. Trace field lines...")
    if not HAS_FAST_TRACER:
        warn("streamtracer not found; using PythonTracer (can be slow).")
    tracer = make_tracer(max_steps=max_steps)
    if max_steps is not None:
        log(f"Tracer max_steps set to: {int(max_steps)}")
    
    seeds = make_seed_points(nseeds, seed_mode, pfss_out.coordinate_frame, br_map=m_pfss.data)
    if seed_mode == "balanced":
        log("Using balanced seeds: mixed area-uniform + weak |Br|-weighted sampling.")
    field_lines = tracer.trace(seeds, pfss_out)
    log(f"Total field lines traced: {len(field_lines)}")

    log("4. 杞崲涓?VTK 骞跺垎閰嶉鑹?..")
    if polar_stretch_max > 0:
        log(f"   Polar stretch ON: max={polar_stretch_max}, lat0={polar_stretch_lat0} deg, power={polar_stretch_power}")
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
    log("Tip: In ParaView, set Coloring='Colors' and disable 'Map Scalars' for direct RGB display.")
    log("Debug arrays in CellData: line_class (0 closed, +1 open+, -1 open-, 2 ambiguous), r0/r1/rmax, polarity_sign.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=str, required=True, help="Input CEA FITS map")
    ap.add_argument("--out_dir", type=str, default="./vtk_out", help="Output directory")
    ap.add_argument("--nrho", type=int, default=40, help="PFSS radial grid points")
    ap.add_argument("--rss", type=float, default=2.5, help="Source surface radius (Rsun)")
    ap.add_argument("--nseeds", type=int, default=1200, help="Number of seeds")
    ap.add_argument("--seed_mode", type=str, default="balanced", choices=["grid", "random", "balanced"])
    ap.add_argument("--max_steps", type=int, default=6000, help="Field-line tracing max steps (increase if warnings appear)")
    ap.add_argument("--keep_ambiguous", action="store_true", help="Keep tracing-incomplete lines (colored gray)")
    ap.add_argument("--polar_stretch_max", type=float, default=0.0, help="Max extra stretch near poles (0 disables)")
    ap.add_argument("--polar_stretch_lat0", type=float, default=45.0, help="Latitude threshold for stretch weighting")
    ap.add_argument("--polar_stretch_power", type=float, default=1.5, help="Latitude decay power for stretch weighting")
    args = ap.parse_args()
    
    run(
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

