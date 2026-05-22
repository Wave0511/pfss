# -*- coding: utf-8 -*-
# cea_map_to_sphere_vtk.py — CEA 磁图 → R=1 球面（无缝 + 逐点RGB）→ VTS/VTP/PLY/PNG

#python cea_map_to_sphere_vtk.py --fits 2200_out\out.fits --out_dir out --radius 1.0 --pct 99.0

import os, argparse
import numpy as np
from astropy.io import fits
import pyvista as pv
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ---------- 读头生成经纬 ----------
def _linear_axis(crval, crpix, cdelt, n):
    i = np.arange(n, dtype=float) + 1.0
    return crval + (i - crpix) * cdelt

def _get_lon_lat(header, nlon, nlat):
    # 经度（deg）
    lon = _linear_axis(
        float(header.get('CRVAL1', 0.0)),
        float(header.get('CRPIX1', 1.0)),
        float(header.get('CDELT1', 360.0 / nlon)),
        nlon
    ) % 360.0

    # 纬度（兼容 deg / CEA-sin(lat)）
    ctype2 = str(header.get('CTYPE2', '')).upper()
    cunit2 = str(header.get('CUNIT2', '')).lower()
    crval2 = float(header.get('CRVAL2', -1.0))
    crpix2 = float(header.get('CRPIX2', 1.0))
    cdelt2 = float(header.get('CDELT2', 2.0 / nlat))

    if ('CEA' in ctype2 and (cunit2.startswith('deg') or float(header.get('PV2_1', 0.0)) == 1.0)):
        lat = _linear_axis(crval2, crpix2, cdelt2, nlat)
    else:
        sinlat = _linear_axis(crval2, crpix2, cdelt2, nlat)
        sinlat = np.clip(sinlat, -1.0, 1.0)
        lat = np.degrees(np.arcsin(sinlat))
    return lon, lat

# ---------- 色标与颜色烘焙 ----------
def _clim_from_percentile(data2d, pct=99.0):
    data = np.asarray(data2d, dtype=float)
    m = np.nanpercentile(np.abs(data), pct)
    if not np.isfinite(m) or m <= 0:
        m = np.nanmax(np.abs(data)) or 1.0
    return (-m, +m)

def _rgb_from_values(vals, vmin, vmax, cmap='RdBu_r'):
    cmap = plt.get_cmap(cmap)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    rgba = cmap(norm(vals))
    rgb = (rgba[:, :3] * 255.0 + 0.5).astype(np.uint8)
    return rgb

# ---------- 结构化球面（经度闭合 + 两极收缩） ----------
def _build_structured(lon_deg, lat_deg, radius=1.0, scalars=None, pole_eps_deg=1e-3):
    lon = np.asarray(lon_deg); lat = np.asarray(lat_deg)
    nlon, nlat = lon.size, lat.size

    # 极点微收缩，避免退化缺圈
    lat = np.clip(lat, -90.0 + pole_eps_deg, 90.0 - pole_eps_deg)

    # 经度闭合：复制第0列到末尾
    lon_ext = np.concatenate([lon, lon[:1] + 360.0]) % 360.0
    nlon_ext = nlon + 1

    phi = np.deg2rad(lon_ext)[None, :].repeat(nlat, axis=0)
    theta = np.deg2rad(90.0 - lat)[:, None].repeat(nlon_ext, axis=1)

    r = float(radius)
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)

    grid = pv.StructuredGrid()
    grid.dimensions = (nlon_ext, nlat, 1)
    grid.points = np.c_[x.ravel(order="F"), y.ravel(order="F"), z.ravel(order="F")]

    if scalars is not None:
        if scalars.shape != (nlat, nlon):
            raise ValueError("scalars 形状应为 (nlat, nlon)")
        scal_ext = np.concatenate([scalars, scalars[:, :1]], axis=1)
        grid.point_data["Br"] = scal_ext.T.reshape(-1, order="F").astype(np.float32)

    return grid

# ---------- 抽壳/缝合/法线（兼容不同 PyVista 版本参数） ----------
def _to_surface_clean_normals(grid, clean_tol=1e-10):
    surf = grid.extract_surface()
    surf = surf.clean(tolerance=clean_tol)
    surf = surf.triangulate()
    try:
        surf = surf.compute_normals(
            cell_normals=True, point_normals=True,
            splitting=False,  # 新版
            auto_orient_normals=True, feature_angle=180.0
        )
    except TypeError:
        try:
            surf = surf.compute_normals(
                cell_normals=True, point_normals=True,
                split=False,     # 旧版
                auto_orient_normals=True, feature_angle=180.0
            )
        except TypeError:
            surf = surf.compute_normals(
                cell_normals=True, point_normals=True,
                auto_orient_normals=True, feature_angle=180.0
            )
    return surf

# ---------- 确保曲面上有 Br；再烘焙逐点 RGB ----------
def _ensure_br_and_bake_rgb(surf, grid, vmin, vmax):
    # 若抽壳后没有 Br，从 grid 采样
    if "Br" not in surf.point_data:
        # 将 grid 的点数据 probe 到 surf 的点上
        surf = surf.sample(grid)
    # 以同一色标把 Br→RGB（逐点）
    br_vals = np.asarray(surf.point_data["Br"], dtype=float).ravel()
    surf.point_data["RGB"] = _rgb_from_values(br_vals, vmin, vmax)
    return surf

# ---------- 离屏渲染 PNG（纯色直显，无光照） ----------
def render_png(surf, out_png, show_edges=False, background="white"):
    p = pv.Plotter(off_screen=True, window_size=(2000, 1500))
    p.set_background(background)
    # 关键：scalars="RGB", rgb=True，避免 ParaView/VTK 的 MapScalars 影响
    p.add_mesh(surf, scalars="RGB", rgb=True, lighting=False, show_edges=show_edges)
    p.enable_anti_aliasing('fxaa')
    p.camera.azimuth = 30; p.camera.elevation = 15; p.camera.zoom(1.2)
    p.show(screenshot=out_png)
    p.close()

def main():
    ap = argparse.ArgumentParser(description="CEA 综合磁图 → R=1 球面（无缝+逐点RGB）并导出 VTK/PLY/PNG")
    ap.add_argument("--fits", required=True, help="CRLN-CEA × CRLT-CEA FITS（Br）")
    ap.add_argument("--out_dir", default=".", help="输出目录")
    ap.add_argument("--radius", type=float, default=1.0, help="球半径（R☉）")
    ap.add_argument("--pct", type=float, default=99.0, help="色阶分位（97~99.5 越小对比越强）")
    ap.add_argument("--clean_tol", type=float, default=1e-10, help="缝合容差，越大越强力去接缝")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 读 FITS
    with fits.open(args.fits, memmap=False) as hdul:
        hdu = next(h for h in hdul if getattr(h, "data", None) is not None and h.data.ndim == 2)
        data2d = np.array(hdu.data, dtype=float)
        hdr    = hdu.header

    nlat, nlon = data2d.shape
    lon_deg, lat_deg = _get_lon_lat(hdr, nlon, nlat)

    # 清 NaN，确定色标
    data2d = np.where(np.isfinite(data2d), data2d, 0.0)
    vmin, vmax = _clim_from_percentile(data2d, pct=args.pct)

    # StructuredGrid（经度闭合，只存 Br 不存 RGB）
    grid = _build_structured(lon_deg, lat_deg, radius=args.radius, scalars=data2d)

    # 抽壳 + 缝合 + 法线
    surf = _to_surface_clean_normals(grid, clean_tol=args.clean_tol)

    # 曲面上确保 Br，并按同一色标烘焙逐点 RGB（n_points×3）
    surf = _ensure_br_and_bake_rgb(surf, grid, vmin, vmax)

    # 保存
    stem = os.path.splitext(os.path.basename(args.fits))[0]
    vts = os.path.join(args.out_dir, f"{stem}_photosphere.vts")
    vtp = os.path.join(args.out_dir, f"{stem}_photosphere_surface.vtp")
    ply = os.path.join(args.out_dir, f"{stem}_photosphere_rgb.ply")
    png = os.path.join(args.out_dir, f"{stem}_photosphere_rgb.png")

    grid.save(vts)
    surf.save(vtp)
    surf.save(ply)
    render_png(surf, png, show_edges=False, background="white")

    print("[SAVE]", vts)
    print("[SAVE]", vtp)
    print("[SAVE]", ply)
    print("[SAVE]", png)
    print(f"[INFO] clim = [{vmin:.3g}, {vmax:.3g}] from percentile {args.pct}")

if __name__ == "__main__":
    main()
