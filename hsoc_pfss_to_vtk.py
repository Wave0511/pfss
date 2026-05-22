# -*- coding: utf-8 -*-
"""
HSOC CEA 综合磁图（Br, CRLN-CEA × CRLT-CEA） → PFSS → VTK（ParaView）
导出：
  * <stem>_photosphere.vts        光球 R=1 的球面（标量=Br），经度闭合避免裂缝，顶=北
  * <stem>_field_lines.vtp        磁力线折线（cell scalar: polarity）
  * <stem>_source_surface.vts     源表面 R=rss 的球面
  * <stem>_pfss.vtm               MultiBlock 汇总

用法：
python hsoc_pfss_to_vtk.py --map 2200_out\out.fits --out_dir "./hsoc_vtk_out" --nrho 40 --rss 2.5 --nseeds 2000 --seed_mode grid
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
from pfsspy.tracing import FortranTracer, PythonTracer

import pyvista as pv

def log(msg): print(f"[INFO] {msg}")
def warn(msg): print(f"[WARN] {msg}")
def err(msg): print(f"[ERROR] {msg}")

# ---------- 1) 行内经度周期插值，填充 NaN/Inf ----------
def fill_nans_periodic_lon(br: np.ndarray) -> np.ndarray:
    br = np.array(br, dtype=np.float64, copy=True)
    nlat, nlon = br.shape
    br[~np.isfinite(br)] = np.nan
    for i in range(nlat):
        row = br[i, :]
        mask = np.isfinite(row)
        if mask.all():
            continue
        if not mask.any():
            row[:] = 0.0
            br[i, :] = row
            continue
        xk = np.flatnonzero(mask).astype(float)
        yk = row[mask].astype(float)
        x_ext = np.concatenate([xk, xk + nlon])
        y_ext = np.concatenate([yk, yk])
        x_full = np.arange(nlon, dtype=float)
        y_full = np.interp(x_full, x_ext, y_ext)
        row[~mask] = y_full[~mask]
        br[i, :] = row
    br[~np.isfinite(br)] = 0.0
    return br

# ---------- 2) Robust 读取 CEA 综合图为 SunPy Map ----------
def load_synoptic_cea_map(fits_path: str) -> "sunpy.map.GenericMap":
    with fits.open(fits_path, memmap=False) as hdul:
        hdu = None
        for h in hdul:
            if h.data is not None and getattr(h.data, "ndim", 0) == 2:
                hdu = h; break
        if hdu is None:
            raise ValueError("FITS 内未找到二维图像平面")
        data = np.array(hdu.data, dtype=np.float64)
        meta = dict(hdu.header)

    nlat, nlon = data.shape

    # 经度：deg
    meta["CTYPE1"] = "CRLN-CEA"
    meta["CUNIT1"] = "deg"
    meta["CRPIX1"] = float(meta.get("CRPIX1", 1.0))
    meta["CRVAL1"] = float(meta.get("CRVAL1", 0.0))
    meta["CDELT1"] = float(meta.get("CDELT1", 360.0 / nlon))

    # 纬度：支持从 Sine Latitude 转角度
    ctype2 = str(meta.get("CTYPE2", "CRLT-CEA")).upper()
    if "CEA" not in ctype2:
        raise ValueError(f"此文件并非 CEA 投影：CTYPE2={meta.get('CTYPE2')}")

    cunit2 = str(meta.get("CUNIT2", "")).lower().strip()
    crpix2 = float(meta.get("CRPIX2", 1.0))
    crval2 = float(meta.get("CRVAL2", -1.0))
    cdelt2 = float(meta.get("CDELT2", 2.0 / nlat))

    if cunit2.startswith("deg"):
        pass
    else:
        crval2 = np.degrees(np.arcsin(np.clip(crval2, -1.0, 1.0)))
        cdelt2 = (180.0/np.pi) * cdelt2
        meta["CUNIT2"] = "deg"

    meta["CTYPE2"] = "CRLT-CEA"
    meta["CRPIX2"] = crpix2
    meta["CRVAL2"] = crval2
    meta["CDELT2"] = cdelt2
    meta["PV2_1"]  = 1.0
    meta["LONPOLE"] = 0.0

    # 单位：用 FITS 合规的 "G"
    if str(meta.get("BUNIT", "")).strip().lower() in ("gauss", "ga"):
        meta["BUNIT"] = "G"
    elif not str(meta.get("BUNIT", "")).strip():
        meta["BUNIT"] = "G"

    check = nlat * abs(meta["CDELT2"]) * (np.pi/2)
    print(f"[CHECK] nlat*CDELT2*pi/2 = {check:.6f} deg（应≈ +180）")

    return sunpy.map.GenericMap(data, meta)

# ---------- 3) 从头计算经纬（像素中心），纬度为角度制 ----------
def lonlat_from_header(h, nlon, nlat):
    crval1 = float(h.get("CRVAL1", 0.0))
    crpix1 = float(h.get("CRPIX1", 1.0))
    cdelt1 = float(h.get("CDELT1", 360.0 / nlon))
    i = np.arange(nlon) + 1.0
    lon = (crval1 + (i - crpix1) * cdelt1) % 360.0

    crval2 = float(h.get("CRVAL2", 90.0))
    crpix2 = float(h.get("CRPIX2", 1.0))
    cdelt2 = float(h.get("CDELT2", -360.0/(np.pi*nlat)))
    j = np.arange(nlat) + 1.0
    lat = crval2 + (j - crpix2) * cdelt2
    return lon, lat

# ---------- 4) 球面 StructuredGrid（经度闭合，避免裂缝；顶=北） ----------
def make_spherical_structured_grid(lon_deg, lat_deg, radius=1.0, scalars_2d=None, scalars_name="Br"):
    nlon = len(lon_deg); nlat = len(lat_deg)
    lon_ext = np.concatenate([lon_deg, lon_deg[:1] + 360.0]) % 360.0
    nlon_ext = nlon + 1
    phi = np.deg2rad(lon_ext)[None, :].repeat(nlat, axis=0)
    theta = np.deg2rad(90.0 - lat_deg)[:, None].repeat(nlon_ext, 1)
    r = float(radius)
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    grid = pv.StructuredGrid()
    grid.dimensions = (nlon_ext, nlat, 1)
    pts = np.c_[x.ravel(order="F"), y.ravel(order="F"), z.ravel(order="F")]
    grid.points = pts
    if scalars_2d is not None:
        if scalars_2d.shape != (nlat, nlon):
            raise ValueError("scalars_2d 形状必须是 (nlat, nlon)")
        scal_ext = np.concatenate([scalars_2d, scalars_2d[:, :1]], axis=1)
        grid.point_data[scalars_name] = scal_ext.T.reshape(-1, order="F")
    return grid

# ---------- 5) 生成种子点；frame 由 pfss_out.coordinate_frame 指定 ----------
def make_seed_points(n_seeds=2000, mode="grid", frame=None):
    """
    mode="grid"：在 [-80,80] × [0,360) 上均匀网格采样
    mode="random": 在同范围内等概率采样（纬度按 sin(lat) 均匀）
    返回 SkyCoord（frame 建议传 pfss_out.coordinate_frame），radius=1 R☉
    """
    if mode == "grid":
        nlon = int(np.sqrt(n_seeds) * 2)
        nlat = max(2, int(np.sqrt(n_seeds)))
        lons = np.linspace(0, 360, nlon, endpoint=False)
        lats = np.linspace(-80, 80, nlat)
        LON, LAT = np.meshgrid(lons, lats, indexing="xy")
        LON = LON.ravel()
        LAT = LAT.ravel()
    elif mode == "random":
        LON = np.random.rand(n_seeds) * 360.0
        # 注意：用 s 作为临时变量名，避免遮蔽 astropy.units as u
        s = (np.random.rand(n_seeds) *
             (np.sin(np.deg2rad(80)) - np.sin(np.deg2rad(-80))) +
             np.sin(np.deg2rad(-80)))
        LAT = np.rad2deg(np.arcsin(s))
    else:
        raise ValueError("seed_mode 只能是 grid / random")

    if frame is None:
        frame = frames.HeliographicCarrington

    return SkyCoord(lon=LON * u.deg, lat=LAT * u.deg,
                    radius=1.0 * u.solRad, frame=frame)


# ---------- 6) FieldLines → PolyData（用 fl.coords & fl.polarity） ----------
def fieldlines_to_polydata(field_lines, scalar_name="polarity"):
    points = []; lines = []; cell_scalars = []; pid = 0
    for fl in field_lines:
        c = fl.coords
        cart = c.cartesian
        x = cart.x.to_value(u.solRad); y = cart.y.to_value(u.solRad); z = cart.z.to_value(u.solRad)
        n = x.size
        if n < 2:
            continue
        pts = np.column_stack([x, y, z])
        points.append(pts)
        lines.append(np.concatenate([[n], np.arange(pid, pid + n, dtype=np.int64)]))
        pid += n
        try:
            pol = int(fl.polarity)  # 0=闭合；±1=开场线按光球 Br 符号
        except Exception:
            pol = 0
        cell_scalars.append(pol)
    if not points:
        warn("没有有效磁力线被生成")
        return pv.PolyData()
    points = np.vstack(points)
    lines = np.hstack(lines).astype(np.int64)
    poly = pv.PolyData()
    poly.points = points
    poly.lines = lines
    poly.cell_data[scalar_name] = np.asarray(cell_scalars, dtype=np.int8)
    return poly

# ---------- 7) 主流程 ----------
def run(map_path, out_dir, nrho=40, rss=2.5, n_seeds=2000, seed_mode="grid"):
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(map_path))[0]

    # 读取磁图（可能是 SineLat 写法，函数内已转成角度制）
    m = load_synoptic_cea_map(map_path)
    h = m.meta
    br = np.array(m.data, dtype=np.float64)
    nlat, nlon = br.shape

    # 清洗 NaN/Inf
    nan_count = int(np.count_nonzero(~np.isfinite(br)))
    if nan_count > 0:
        log(f"[CLEAN] 检测到 {nan_count} 个 NaN/Inf；按经度周期插值填充")
        br = fill_nans_periodic_lon(br)
        # 再自检（不是必须）
        check = nlat * abs(h.get("CDELT2", 360.0/(np.pi*nlat))) * (np.pi/2)
        print(f"[CHECK] nlat*CDELT2*pi/2 = {check:.6f} deg（应≈ +180）")

    if not np.isfinite(br).all():
        raise ValueError("清洗后仍存在非有限数，请检查输入磁图。")

    # 统一“显示/导出”头为顶=北（CRVAL2=+90, CDELT2<0）
    cdelt2 = 360.0 / (np.pi * nlat)
    h["NAXIS1"], h["NAXIS2"] = nlon, nlat
    h["CTYPE1"]  = "CRLN-CEA"; h["CUNIT1"]  = "deg"; h["CRPIX1"]  = 1.0; h["CRVAL1"]  = 0.0; h["CDELT1"]  = 360.0 / nlon
    h["CTYPE2"]  = "CRLT-CEA"; h["CUNIT2"]  = "deg"; h["CRPIX2"]  = 1.0; h["CRVAL2"]  = 90.0; h["CDELT2"]  = -cdelt2
    h["PV2_1"]   = 1.0;        h["LONPOLE"] = 0.0
    if str(h.get("BUNIT","")).strip().lower() in ("gauss","ga") or not str(h.get("BUNIT","")).strip():
        h["BUNIT"] = "G"

    # === PFSS 仅用的“临时翻转”（满足 pfsspy 要求：南在上、CDELT2>0） ===
    h_pfss = h.copy()
    h_pfss["CRVAL2"] = -90.0
    h_pfss["CDELT2"] = +cdelt2
    br_pfss = np.flipud(br)  # 数据上下翻
    m_pfss = sunpy.map.GenericMap(br_pfss, h_pfss)

    # PFSS
    log(f"PFSS 输入：nrho={nrho}, rss={rss}")
    pfss_in = pfsspy.Input(m_pfss, int(nrho), float(rss))
    pfss_out = pfsspy.pfss(pfss_in)
    log("PFSS 完成")

    # Tracer（用 PFSS 输出的坐标系避免 observer 转换问题）
    try:
        tracer = FortranTracer(); log("使用 FortranTracer")
    except Exception:
        tracer = PythonTracer(); log("使用 PythonTracer")

    seeds = make_seed_points(n_seeds=int(n_seeds), mode=seed_mode, frame=pfss_out.coordinate_frame)
    field_lines = tracer.trace(seeds, pfss_out)
    log(f"共生成磁力线 {len(field_lines)} 条")

    # Build 球面（用于 ParaView，保持顶=北显示）
    lon_deg, lat_deg = lonlat_from_header(h, nlon, nlat)
    photosphere = make_spherical_structured_grid(lon_deg, lat_deg, radius=1.0, scalars_2d=br, scalars_name="Br")
    source_surface = make_spherical_structured_grid(lon_deg, lat_deg, radius=float(rss), scalars_2d=None)

    # 磁力线 → PolyData
    fl_poly = fieldlines_to_polydata(field_lines, scalar_name="polarity")

    # 保存
    photosphere_path    = os.path.join(out_dir, f"{stem}_photosphere.vts")
    source_surface_path = os.path.join(out_dir, f"{stem}_source_surface.vts")
    field_lines_path    = os.path.join(out_dir, f"{stem}_field_lines.vtp")
    photosphere.save(photosphere_path)
    source_surface.save(source_surface_path)
    fl_poly.save(field_lines_path)
    log(f"[SAVE] {photosphere_path}")
    log(f"[SAVE] {source_surface_path}")
    log(f"[SAVE] {field_lines_path}")

    # MultiBlock
    mb = pv.MultiBlock()
    mb["photosphere"]    = photosphere
    mb["field_lines"]    = fl_poly
    mb["source_surface"] = source_surface
    multiblock_path = os.path.join(out_dir, f"{stem}_pfss.vtm")
    mb.save(multiblock_path)
    log(f"[SAVE] {multiblock_path}")
    log("全部完成。可在 ParaView 直接打开 *_pfss.vtm。")

def main():
    ap = argparse.ArgumentParser(description="CEA 综合磁图 → PFSS → VTK（ParaView）")
    ap.add_argument("--map", type=str, required=True, help="CEA 综合磁图 FITS（CRLN-CEA×CRLT-CEA, Br）")
    ap.add_argument("--out_dir", type=str, default="./vtk_out", help="输出目录")
    ap.add_argument("--nrho", type=int, default=40, help="径向网格数（PFSS）")
    ap.add_argument("--rss", type=float, default=2.5, help="源表面半径（R☉）")
    ap.add_argument("--nseeds", type=int, default=2000, help="磁力线种子条数（近似）")
    ap.add_argument("--seed_mode", type=str, default="grid", choices=["grid", "random"], help="种子分布方式")
    args = ap.parse_args()
    run(args.map, args.out_dir, args.nrho, args.rss, args.nseeds, args.seed_mode)

if __name__ == "__main__":
    main()
