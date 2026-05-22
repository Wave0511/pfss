# -*- coding: utf-8 -*-
"""
HSOC CEA 综合磁图（Br, CRLN-CEA × CRLT-CEA） → PFSS → VTK（ParaView）
新增：把当前 Br 磁图直接贴到 R=1 球面，输出带 Br 与 RGB 直显颜色的 VTK 与 PNG 预览。

运行示例：
python hsoc_pfss_to_vtk1.py --map 2200_out\out.fits --out_dir hsoc_vtk_out1 --nrho 40 --rss 2.5 --nseeds 1000 --seed_mode grid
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def log(msg): print(f"[INFO] {msg}")
def warn(msg): print(f"[WARN] {msg}")
def err(msg): print(f"[ERROR] {msg}")


# ---------- 基础：清 NaN/Inf ----------
def fill_nans_periodic_lon(br: np.ndarray) -> np.ndarray:
    br = np.array(br, dtype=np.float64, copy=True)
    nlat, nlon = br.shape
    br[~np.isfinite(br)] = np.nan
    if not np.any(np.isnan(br)):
        return br
    for i in range(nlat):
        row = br[i, :]
        m = np.isfinite(row)
        if m.all():
            continue
        if not m.any():
            row[:] = 0.0
            br[i, :] = row
            continue
        xk = np.flatnonzero(m).astype(float)
        yk = row[m].astype(float)
        x_ext = np.concatenate([xk, xk + nlon])
        y_ext = np.concatenate([yk, yk])
        x_full = np.arange(nlon, dtype=float)
        y_full = np.interp(x_full, x_ext, y_ext)
        row[~m] = y_full[~m]
        br[i, :] = row
    br[~np.isfinite(br)] = 0.0
    return br


# ---------- 读取并规范 CEA WCS（顶行 = 北极；供显示和贴图用） ----------
def load_synoptic_cea_map(fits_path: str) -> "sunpy.map.GenericMap":
    with fits.open(fits_path, memmap=False) as hdul:
        hdu = next((h for h in hdul if h.data is not None and getattr(h.data, "ndim", 0) == 2), None)
        if hdu is None:
            raise ValueError("FITS 内未找到二维图像平面")
        data = np.array(hdu.data, dtype=np.float64)
        meta = dict(hdu.header)

    nlat, nlon = data.shape

    # 经度轴：度
    meta["CTYPE1"] = "CRLN-CEA"
    meta["CUNIT1"] = "deg"
    meta["CRPIX1"] = 1.0
    meta["CRVAL1"] = 0.0
    meta["CDELT1"] = 360.0 / nlon

    # 纬度轴（CEA：sin(lat) 等步长；等效度） 顶行=北 → CDELT2 为负
    meta["CTYPE2"] = "CRLT-CEA"
    meta["CUNIT2"] = "deg"
    meta["CRPIX2"] = 1.0
    meta["CRVAL2"] = 90.0
    meta["CDELT2"] = -(360.0 / (np.pi * nlat))

    meta["PV2_1"] = 1.0
    meta["LONPOLE"] = 0.0

    # 补全观测/太阳/观察者元数据，减少 warning
    meta.setdefault("DATE-AVG", "2025-01-01T00:00:00")
    meta.setdefault("DSUN_OBS", 1.496e11)     # m
    meta.setdefault("RSUN_REF", 6.957e8)      # m
    meta.setdefault("HGLN_OBS", 0.0)
    meta.setdefault("HGLT_OBS", 0.0)
    meta.setdefault("CRLN_OBS", 0.0)
    meta.setdefault("CRLT_OBS", 0.0)

    # 单位尽量用 FITS 标准的 "G" 避免 pfsspy 单位解析 warning
    if not str(meta.get("BUNIT", "")).strip():
        meta["BUNIT"] = "G"

    return sunpy.map.GenericMap(data, meta)


# ---------- 转成 pfsspy 需要的“顶南 + 正 CDELT2”的临时 Map ----------
def make_pfss_compatible_map_for_cea(m: "sunpy.map.GenericMap") -> "sunpy.map.GenericMap":
    br = np.array(m.data, dtype=float)
    nlat, nlon = br.shape

    # 顶北 -> 顶南
    br_pfss = np.flipud(br)

    h = dict(m.meta)
    h["NAXIS1"], h["NAXIS2"] = nlon, nlat
    h["CTYPE1"]  = "CRLN-CEA"; h["CUNIT1"] = "deg"; h["CRPIX1"] = 1.0; h["CRVAL1"] = 0.0; h["CDELT1"] = 360.0 / nlon
    h["CTYPE2"]  = "CRLT-CEA"; h["CUNIT2"] = "deg"; h["CRPIX2"] = 1.0
    h["CRVAL2"]  = -90.0
    h["CDELT2"]  =  (360.0 / (np.pi * nlat))   # 正号！！！

    h["PV2_1"]   = 1.0
    h["LONPOLE"] = 0.0

    h.setdefault("DATE-AVG", "2025-01-01T00:00:00")
    h.setdefault("DSUN_OBS", 1.496e11)
    h.setdefault("RSUN_REF", 6.957e8)
    h.setdefault("HGLN_OBS", 0.0)
    h.setdefault("HGLT_OBS", 0.0)
    h.setdefault("CRLN_OBS", 0.0)
    h.setdefault("CRLT_OBS", 0.0)
    h.setdefault("BUNIT", "G")

    check = nlat * h["CDELT2"] * (np.pi/2)
    print(f"[CHECK PFSS] nlat*CDELT2*pi/2 = {check:.6f} deg (应≈ +180)")

    return sunpy.map.GenericMap(br_pfss, h)


# ---------- 由 (nlat,nlon) 构造经纬度中心（真实纬度：通过 sinlat 反算） ----------
def lonlat_centers_top_north(nlat: int, nlon: int):
    dlon = 360.0 / nlon
    lon = np.arange(nlon) * dlon
    j = np.arange(nlat)   # 0=顶行（北）
    sinlat_center = -1.0 + (j + 0.5) * (2.0 / nlat)         # 南→北递增
    lat_south_to_north = np.degrees(np.arcsin(np.clip(sinlat_center, -1.0, 1.0)))
    lat = lat_south_to_north[::-1]                           # 匹配“顶=北”的数组
    return lon, lat


# ---------- 颜色映射：把 Br 映射成 RGB（uint8），用于“直显” ----------
def br_to_rgb_uint8(br2d: np.ndarray, pct=99.0, cmap_name="RdBu_r") -> np.ndarray:
    v = np.abs(br2d)
    vmax = np.nanpercentile(v[np.isfinite(v)], pct) if np.any(np.isfinite(v)) else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = np.nanmax(v) or 1.0
    norm = np.clip((br2d / vmax) * 0.5 + 0.5, 0.0, 1.0)  # [-vmax,vmax] → [0,1]
    cmap = matplotlib.cm.get_cmap(cmap_name)
    rgba = cmap(norm, bytes=True)  # uint8 RGBA
    rgb = rgba[..., :3].copy()
    rgb[~np.isfinite(br2d)] = 128  # NaN → 中性灰
    return rgb


# ---------- 把 Br 贴到 R=1 球面（经度闭合），返回 VTK 网格 ----------
def build_photosphere_surface(br2d: np.ndarray, radius: float = 1.0, pct: float = 99.0):
    """
    输入：
      br2d  : (nlat,nlon) Br（顶行=北极）
      radius: 球半径（R☉）
      pct   : 颜色动态范围百分位
    返回：
      grid_vts: pv.StructuredGrid（nlon+1, nlat, 1），带 point_data["Br"] 与 ["RGB"]
      poly_vtp: pv.PolyData（四边形面片），同样带 Br 与 RGB
    """
    br = np.array(br2d, dtype=np.float64, copy=True)
    nlat, nlon = br.shape

    # 经度闭合：复制第0列到末尾
    br_ext = np.concatenate([br, br[:, :1]], axis=1)  # (nlat, nlon+1)
    nlon_ext = nlon + 1

    lon_centers, lat_centers = lonlat_centers_top_north(nlat, nlon)
    lon_ext = np.concatenate([lon_centers, lon_centers[:1] + 360.0]) % 360.0

    phi = np.deg2rad(lon_ext)[None, :].repeat(nlat, axis=0)
    theta = np.deg2rad(90.0 - lat_centers)[:, None].repeat(nlon_ext, axis=1)

    r = float(radius)
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)

    # StructuredGrid
    grid = pv.StructuredGrid()
    grid.dimensions = (nlon_ext, nlat, 1)
    pts = np.c_[x.ravel(order="F"), y.ravel(order="F"), z.ravel(order="F")]
    grid.points = pts
    grid.point_data["Br"] = br_ext.T.reshape(-1, order="F").astype(np.float32)
    rgb = br_to_rgb_uint8(br_ext, pct=float(pct))
    grid.point_data["RGB"] = rgb.transpose(1, 0, 2).reshape(-1, 3, order="F").astype(np.uint8)
    grid.set_active_scalars("RGB")

    # PolyData（四边形）
    quads = []
    for j in range(nlat - 1):
        for i in range(nlon_ext - 1):
            p0 = i + j * nlon_ext
            p1 = (i + 1) + j * nlon_ext
            p2 = (i + 1) + (j + 1) * nlon_ext
            p3 = i + (j + 1) * nlon_ext
            quads.append([4, p0, p1, p2, p3])
    quads = np.array(quads, dtype=np.int64).ravel()

    poly = pv.PolyData()
    poly.points = pts
    poly.faces = quads
    poly.point_data["Br"] = grid.point_data["Br"].copy()
    poly.point_data["RGB"] = grid.point_data["RGB"].copy()
    poly.set_active_scalars("RGB")

    return grid, poly


def save_photosphere_surface(grid_vts: pv.StructuredGrid,
                             poly_vtp: pv.PolyData,
                             out_dir: str,
                             stem: str,
                             make_png: bool = True):
    os.makedirs(out_dir, exist_ok=True)
    vts_path = os.path.join(out_dir, f"{stem}_photosphere_surface.vts")
    vtp_path = os.path.join(out_dir, f"{stem}_photosphere_surface.vtp")
    grid_vts.save(vts_path)
    poly_vtp.save(vtp_path)
    log(f"[SAVE] {vts_path}")
    log(f"[SAVE] {vtp_path}")

    if make_png:
        try:
            pv.global_theme.lighting = False
            p = pv.Plotter(off_screen=True, window_size=(1200, 900))
            p.set_background("white")
            p.add_mesh(poly_vtp, scalars="RGB", rgb=True, lighting=False, show_edges=False)
            p.camera_position = "xy"
            p.show(auto_close=False)
            png_path = os.path.join(out_dir, f"{stem}_photosphere_surface.png")
            p.screenshot(png_path)
            p.close()
            log(f"[SAVE] {png_path}")
        except Exception as e:
            warn(f"PNG 渲染失败：{e}")


# ---------- 磁力线 → PolyData（改：统一黑色） ----------
def fieldlines_to_polydata(field_lines, scalar_name="polarity"):
    points = []
    lines = []
    scalars = []
    pid = 0
    for fl in field_lines:
        coords = getattr(fl, "coords", getattr(fl, "_coords", None))
        if coords is None:
            continue
        coords = coords.cartesian
        x = coords.x.to_value(u.solRad)
        y = coords.y.to_value(u.solRad)
        z = coords.z.to_value(u.solRad)
        n = x.size
        if n < 2:
            continue
        xyz = np.vstack([x, y, z]).T
        points.append(xyz)
        lines.append(np.concatenate([[n], np.arange(pid, pid + n, dtype=np.int64)]))
        pid += n
        pol = getattr(fl, "br", None)
        if pol is not None and len(pol) > 0:
            p = float(np.sign(pol[0]))
        else:
            p = 0.0
        scalars.append(p)

    if not points:
        warn("没有有效磁力线被生成")
        return pv.PolyData()

    points = np.vstack(points)
    lines = np.hstack(lines).astype(np.int64)
    poly = pv.PolyData()
    poly.points = points
    poly.lines = lines

    # 保留极性信息（可选用）
    poly.cell_data[scalar_name] = np.array(scalars, dtype=np.float32)

    # 新增：每个点赋固定黑色 RGB(0,0,0)
    n_pts = points.shape[0]
    rgb = np.zeros((n_pts, 3), dtype=np.uint8)
    poly.point_data["RGB"] = rgb
    poly.set_active_scalars("RGB")

    return poly


# ---------- 生成种子点：关键在于直接使用 pfss_out.coordinate_frame ----------
def make_seed_points(n_seeds=2000, mode="grid", frame=None):
    """
    在给定 frame（建议传 pfss_out.coordinate_frame）下生成 seeds，
    这样自带相同的 observer/obstime，不会再触发转换报错。
    """
    if mode == "grid":
        nlon = int(np.sqrt(n_seeds) * 2)
        nlat = max(2, int(np.sqrt(n_seeds)))
        LON = np.linspace(0.0, 360.0, nlon, endpoint=False)
        LAT = np.linspace(-80.0, 80.0, nlat)
        LON, LAT = np.meshgrid(LON, LAT, indexing="xy")
        LON = LON.ravel()
        LAT = LAT.ravel()
    elif mode == "random":
        LON = np.random.rand(n_seeds) * 360.0
        u_s = np.random.rand(n_seeds) * (np.sin(np.deg2rad(80)) - np.sin(np.deg2rad(-80))) + np.sin(np.deg2rad(-80))
        LAT = np.rad2deg(np.arcsin(u_s))
    else:
        raise ValueError("mode 仅支持 'grid' 或 'random'")

    if frame is not None:
        seeds = SkyCoord(lon=LON * u.deg,
                         lat=LAT * u.deg,
                         radius=1.0 * u.solRad,
                         frame=frame)
    else:
        # 兜底，不推荐；最好总是传 frame=pfss_out.coordinate_frame
        seeds = SkyCoord(lon=LON * u.deg,
                         lat=LAT * u.deg,
                         radius=1.0 * u.solRad,
                         frame=frames.HeliographicCarrington)
    return seeds


# ---------- 主流程 ----------
def run(map_path, out_dir, nrho=40, rss=2.5, n_seeds=800, seed_mode="grid"):
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(map_path))[0]

    # 1) 读 CEA 综合图（顶行=北极）+ 清洗
    m = load_synoptic_cea_map(map_path)
    h = m.meta
    br = np.array(m.data, dtype=np.float64)
    nlat, nlon = br.shape

    nan_count = int(np.count_nonzero(~np.isfinite(br)))
    if nan_count > 0:
        log(f"[CLEAN] 检测到 {nan_count} 个 NaN/Inf；按经度周期插值填充")
        br = fill_nans_periodic_lon(br)
    if not np.isfinite(br).all():
        raise ValueError("清洗后仍存在非有限数，请检查输入磁图。")

    # 保持 WCS 一致（顶北）
    h["NAXIS1"], h["NAXIS2"] = nlon, nlat
    h["CTYPE1"]  = "CRLN-CEA"; h["CUNIT1"] = "deg"; h["CRPIX1"] = 1.0; h["CRVAL1"] = 0.0; h["CDELT1"] = 360.0 / nlon
    h["CTYPE2"]  = "CRLT-CEA"; h["CUNIT2"] = "deg"; h["CRPIX2"] = 1.0
    h["CRVAL2"]  = 90.0
    h["CDELT2"]  = -(360.0 / (np.pi * nlat))
    h["PV2_1"]   = 1.0; h["LONPOLE"] = 0.0
    h.setdefault("BUNIT", "G")
    h.setdefault("DATE-AVG", "2025-01-01T00:00:00")
    h.setdefault("DSUN_OBS", 1.496e11)
    h.setdefault("RSUN_REF", 6.957e8)
    h.setdefault("HGLN_OBS", 0.0)
    h.setdefault("HGLT_OBS", 0.0)
    h.setdefault("CRLN_OBS", 0.0)
    h.setdefault("CRLT_OBS", 0.0)
    m = sunpy.map.GenericMap(br, h)

    check = nlat * abs(h["CDELT2"]) * (np.pi/2)
    print(f"[CHECK] nlat*CDELT2*pi/2 = {check:.6f} deg（应≈ +180）")

    # 2) PFSS：仅对 pfsspy 构造“顶南+正号”的临时 Map
    log(f"PFSS 输入：nrho={nrho}, rss={rss}")
    m_pfss = make_pfss_compatible_map_for_cea(m)
    pfss_in = pfsspy.Input(m_pfss, int(nrho), float(rss))
    pfss_out = pfsspy.pfss(pfss_in)
    log("PFSS 完成")

    # 3) 追踪磁力线 —— 种子直接在 pfss_out.coordinate_frame 下创建
    try:
        tracer = FortranTracer()
        log("使用 FortranTracer")
    except Exception:
        tracer = PythonTracer()
        log("使用 PythonTracer")

    frame_out = pfss_out.coordinate_frame  # 自带 observer/obstime
    seeds = make_seed_points(n_seeds=int(n_seeds), mode=seed_mode, frame=frame_out)
    field_lines = tracer.trace(seeds, pfss_out)
    log(f"共生成磁力线 {len(field_lines)} 条")

    # 4) 保存磁力线（黑色）
    fl_poly = fieldlines_to_polydata(field_lines, scalar_name="polarity")
    fl_path = os.path.join(out_dir, f"{stem}_field_lines.vtp")
    fl_poly.save(fl_path)
    log(f"[SAVE] {fl_path}")

    # 5) 生成并保存“带磁面球体”（R=1，Br + RGB，闭合无缝）
    grid_vts, poly_vtp = build_photosphere_surface(br, radius=1.0, pct=99.0)
    save_photosphere_surface(grid_vts, poly_vtp, out_dir, stem, make_png=True)

    # 6) MultiBlock 汇总（一次打开）
    mb = pv.MultiBlock()
    mb["photosphere_surface"] = poly_vtp
    mb["field_lines"] = fl_poly
    multiblock_path = os.path.join(out_dir, f"{stem}_pfss.vtm")
    mb.save(multiblock_path)
    log(f"[SAVE] {multiblock_path}")

    log("全部完成：已输出磁力线（黑色） + 纯色直显的 R=1 磁面球体。")


def main():
    ap = argparse.ArgumentParser(description="CEA 综合磁图 → PFSS + 磁力线 → R=1 球面贴图（Br & RGB）→ VTK/PNG")
    ap.add_argument("--map", type=str, required=True, help="CEA 综合磁图 FITS（CRLN-CEA×CRLT-CEA, Br）")
    ap.add_argument("--out_dir", type=str, default="./vtk_out", help="输出目录")
    ap.add_argument("--nrho", type=int, default=40, help="PFSS 径向网格数")
    ap.add_argument("--rss", type=float, default=2.5, help="源表面半径（R☉）")
    ap.add_argument("--nseeds", type=int, default=800, help="磁力线种子数（近似，越大越密）")
    ap.add_argument("--seed_mode", type=str, default="grid", choices=["grid", "random"], help="种子分布方式")
    args = ap.parse_args()
    run(args.map, args.out_dir, args.nrho, args.rss, args.nseeds, args.seed_mode)


if __name__ == "__main__":
    main() 