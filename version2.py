# -*- coding: utf-8 -*-
"""
HSOC / HMI synoptic Br (CEA, CRLN-CEA × CRLT-CEA) → 球面 VTK（PolyData，经度首尾裁掉后闭合）
- 规范头信息到 CEA / Carrington
- 净磁通零点校正
- 经度周期插值填补 NaN
- ★ 丢掉原始矩阵最左和最右两列，避免拼接坏带
- 映射到 R=1 球面，使用 PolyData 手写 faces，经度闭合

输出：hsoc_vtk_out_poly/true_photosphere_br_sphere_poly.vtp
"""

import matplotlib
matplotlib.use("Agg")  # 无交互后端
import os
import numpy as np
import sunpy.map
from astropy.io import fits
import pyvista as pv

OUT_DIR = "./hsoc_vtk_out_poly"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------- NaN 经度插值 ----------
def fill_nans_periodic_lon(br2d: np.ndarray) -> np.ndarray:
    """
    沿经度方向做周期线性插值来填补 NaN。
    - 对每一条纬线单独插值；
    - 若整行都是 NaN，则置 0；
    """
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
        x_full = np.arange(nlon, dtype=float)
        y_full = np.interp(x_full, x_ext, y_ext)
        row[~m] = y_full[~m]
        br[j, :] = row

    br[~np.isfinite(br)] = 0.0
    return br


# ---------- 规范 CEA / Carrington ----------
def normalize_map_to_cea(m_map):
    Ny, Nx = m_map.data.shape
    m_map.meta['CTYPE1'] = 'CRLN-CEA'
    m_map.meta['CTYPE2'] = 'CRLT-CEA'
    m_map.meta['CUNIT1'] = 'deg'
    m_map.meta['CUNIT2'] = 'deg'
    m_map.meta['CDELT1'] = 360.0 / float(Nx)
    m_map.meta['CDELT2'] = 360.0 / (float(Ny) * np.pi)
    m_map.meta['CRPIX1'] = 0.5
    m_map.meta['CRVAL1'] = 0.0
    m_map.meta['CRPIX2'] = (Ny + 1) / 2.0
    m_map.meta['CRVAL2'] = 0.0
    m_map.meta['LONPOLE'] = 0.0
    m_map.meta.setdefault('HGLN_OBS', 0.0)
    m_map.meta.setdefault('HGLT_OBS', 0.0)
    return m_map


# ---------- 净磁通校正 ----------
def correct_br_map(original_map):
    br_original = original_map.data.astype(float)
    Ny, Nx = br_original.shape

    lon = ((np.arange(Nx) - (original_map.meta['CRPIX1'] - 1))
           * original_map.meta['CDELT1'] + original_map.meta['CRVAL1'])
    lat = ((np.arange(Ny) - (original_map.meta['CRPIX2'] - 1))
           * original_map.meta['CDELT2'] + original_map.meta['CRVAL2'])

    lon_grid, lat_grid = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    lon_step = np.deg2rad(original_map.meta['CDELT1'])
    lat_step = np.deg2rad(original_map.meta['CDELT2'])
    pixel_area = np.cos(lat_grid) * lat_step * lon_step

    delta_B_before = np.nansum(br_original * pixel_area)
    correction = delta_B_before / (4.0 * np.pi)
    br_corrected = br_original - correction
    delta_B_after = np.nansum(br_corrected * pixel_area)

    meta_new = original_map.meta.copy()
    meta_new.setdefault("BUNIT", "G")
    corrected_map = sunpy.map.Map((br_corrected, meta_new))

    print(f"[FluxBalance] 前净磁通 (G·sr): {delta_B_before:.6e}")
    print(f"[FluxBalance] 每像素扣除 (G): {correction:.6e}")
    print(f"[FluxBalance] 后净磁通 (~0): {delta_B_after:.6e}")
    return corrected_map


# ---------- 球面 PolyData（丢掉首尾经度列，再闭合） ----------
def map_to_sphere_polydata(br_map, radius=1.0):
    data = np.array(br_map.data, dtype=float)
    nlat, nlon = data.shape

    print(f"[INFO] 原始尺寸: nlat={nlat}, nlon={nlon}")
    print(f"[DEBUG] 原始首尾列 min/max: col0={np.nanmin(data[:,0]):.3g}/{np.nanmax(data[:,0]):.3g}, "
          f"col-1={np.nanmin(data[:,-1]):.3g}/{np.nanmax(data[:,-1]):.3g}")

    # 先做 NaN 填补
    data = fill_nans_periodic_lon(data)

    # ★ 关键：丢掉左右各 1 列（经度首尾）
    if nlon > 4:
        data = data[:, 1:-1]
    nlat, nlon = data.shape
    print(f"[INFO] 裁剪后尺寸: nlat={nlat}, nlon={nlon}")

    # 构造 lat, phi
    lat = np.linspace(-np.pi/2, np.pi/2, nlat)
    phi = np.linspace(0, 2*np.pi, nlon, endpoint=False)
    lat_grid, phi_grid = np.meshgrid(lat, phi, indexing='ij')

    x = radius * np.cos(lat_grid) * np.cos(phi_grid)
    y = radius * np.cos(lat_grid) * np.sin(phi_grid)
    z = radius * np.sin(lat_grid)

    points = np.column_stack([
        x.ravel(order='C'),
        y.ravel(order='C'),
        z.ravel(order='C'),
    ])

    faces = []
    for j in range(nlat - 1):
        for i in range(nlon):
            i_next = (i + 1) % nlon
            p0 = j * nlon + i
            p1 = j * nlon + i_next
            p2 = (j + 1) * nlon + i_next
            p3 = (j + 1) * nlon + i
            faces.extend([4, p0, p1, p2, p3])
    faces = np.array(faces, dtype=np.int64)

    poly = pv.PolyData(points, faces)

    br_phys = data.astype(np.float32).ravel(order='C')
    poly["B_r"] = br_phys
    poly["B_r_abs"] = np.abs(br_phys)
    poly["B_r_log"] = np.log10(np.abs(br_phys) + 1e-6)
    return poly


# ---------- 主流程 ----------
def main():
    gong_fname = r'2200_out\out.fits'
    try:
        with fits.open(gong_fname) as hdul:
            data = hdul[0].data
            header = hdul[0].header

        header.setdefault('DATE-AVG', '2025-09-06T00:00:00')
        header.setdefault('DSUN_OBS', 1.496e11)
        header.setdefault('RSUN_REF', 6.957e8)
        header.setdefault('RSUN_OBS', 6.957e8 / 1.496e11 * 206264.8)

        Ny, Nx = data.shape
        header['CTYPE1'] = 'CRLN-CEA'
        header['CTYPE2'] = 'CRLT-CEA'
        header['CUNIT1'] = 'deg'
        header['CUNIT2'] = 'deg'
        header['CDELT1'] = 360.0 / float(Nx)
        header['CDELT2'] = 360.0 / (float(Ny) * np.pi)
        header['CRPIX1'] = 0.5
        header['CRVAL1'] = 0.0
        header['CRPIX2'] = (Ny + 1) / 2.0
        header['CRVAL2'] = 0.0
        header['LONPOLE'] = 0.0
        header['HGLN_OBS'] = 0.0
        header['HGLT_OBS'] = 0.0

        gong_map = sunpy.map.Map((data, header))
        gong_map = normalize_map_to_cea(gong_map)
        print("[IO] FITS map loaded & WCS normalized")
    except Exception as e:
        print(f"[ERROR] 读取/规范 FITS 失败：{e}")
        return

    try:
        gong_map_corr = correct_br_map(gong_map)
        print("[FluxBalance] done")
    except Exception as e:
        print(f"[ERROR] 净磁通校正失败：{e}")
        return

    try:
        poly = map_to_sphere_polydata(gong_map_corr, radius=1.0)
        out_path = os.path.join(OUT_DIR, "true_photosphere_br_sphere_poly.vtp")
        poly.save(out_path)
        print(f"[VTK] 写出：{out_path}")
        print("  - point_data: 'B_r' / 'B_r_abs' / 'B_r_log'")
        print("  - ParaView 中 Coloring 选 B_r，范围设为 [-25, 25] 即可。")
    except Exception as e:
        print(f"[ERROR] VTK 写出失败：{e}")


if __name__ == "__main__":
    main()
