# pfss_hmi_vtk.py
# -*- coding: utf-8 -*-
"""
HMI PFSS extrapolation (Br synoptic, CEA) with 3D plotting & VTK export
-----------------------------------------------------------------------
- 支持：--time 自动推 CR 并下载 HMI Synoptic_Mr（CEA，径向磁场）
- 支持：--cr 指定 CR；--map 指向本地同步图（CEA 或 CAR；TAN 会拒绝）
- --sym_vlim 可设定对称色标范围（G），例如 --sym_vlim 50 表示 ±50 G
- 防呆：matplotlib 用 Agg 后端；过滤 SunpyMetadataWarning
- 修复：绘图前清空 plot_settings 的 vmin/vmax，避免与 norm 冲突
- 导出：输入/源表面/中间半径切片 PNG，磁力线/球体/纹理 VTK
"""

import os
import argparse
import warnings
import numpy as np
import astropy.units as u
import astropy.constants as const
from astropy.utils.data import download_file

# ---- Matplotlib 后端设为 Agg，避免 Qt 冲突 ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import sunpy.map
from sunpy.util.exceptions import SunpyMetadataWarning
from sunpy.coordinates.sun import carrington_rotation_number
from pfsspy import utils as pfutils
import pfsspy
from pfsspy import tracing
import pyvista as pv
from astropy.coordinates import SkyCoord

warnings.filterwarnings("ignore", category=SunpyMetadataWarning)


def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)


def guess_cr_from_time(timestr: str) -> int:
    return int(carrington_rotation_number(timestr))


def load_hmi_synoptic_map(args) -> sunpy.map.GenericMap:
    if args.map:
        m = sunpy.map.Map(args.map)
        c1, c2 = m.meta.get('CTYPE1', ''), m.meta.get('CTYPE2', '')
        if ('CEA' in c1) and ('CEA' in c2):
            return m
        if ('CAR' in c1) or ('CAR' in c2) or ('CEA' not in c1 + c2 and ('CRLN' in c1 and 'CRLT' in c2)):
            print("[INFO] 输入为 CAR/等经纬同步图，正在转换为 CEA ...")
            return pfutils.car_to_cea(m)
        raise RuntimeError(f"[ERROR] 输入投影不是 CEA/CAR：CTYPE=({c1},{c2})。PFSS 需要 CEA（或由 CAR 转换）同步图。")

    if args.cr is not None:
        cr = int(args.cr)
    elif args.time is not None:
        cr = guess_cr_from_time(args.time)
    else:
        raise ValueError("请提供 --map 或 --cr 或 --time 之一。")

    url = f"http://jsoc.stanford.edu/data/hmi/synoptic/hmi.Synoptic_Mr.{cr}.fits"
    print(f"[INFO] 下载 HMI Synoptic_Mr (CR={cr})：{url}")
    fname = download_file(url, cache=True, timeout=120)
    m = sunpy.map.Map(fname)

    c1, c2 = m.meta.get('CTYPE1', ''), m.meta.get('CTYPE2', '')
    if ('CEA' not in c1) or ('CEA' not in c2):
        if ('CAR' in c1) or ('CAR' in c2):
            print("[WARN] 下载文件不是 CEA，尝试 CAR->CEA ...")
            m = pfutils.car_to_cea(m)
        else:
            raise RuntimeError(f"[ERROR] 下载的同步图不是 CEA（CTYPE=({c1},{c2})）。")
    return m


def assert_cea(m: sunpy.map.GenericMap):
    c1, c2 = m.meta.get('CTYPE1', ''), m.meta.get('CTYPE2', '')
    if ('CEA' not in c1) or ('CEA' not in c2):
        raise RuntimeError(f"Need CEA synoptic map, got {c1}/{c2}")


def finite_clean(m: sunpy.map.GenericMap) -> sunpy.map.GenericMap:
    data = m.data
    if not np.isfinite(data).all():
        dd = data.copy()
        dd[~np.isfinite(dd)] = 0.0
        m = sunpy.map.Map(dd, m.meta)
    return m


def set_axes_lims(ax):
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)


def create_surface_texture(map_data: sunpy.map.GenericMap, radius=1.0) -> pv.StructuredGrid:
    data = map_data.data
    nx, ny = data.shape
    phi = np.linspace(0, 2 * np.pi, ny, endpoint=False)
    theta = np.linspace(0, np.pi, nx)
    phi, theta = np.meshgrid(phi, theta)
    x = radius * np.sin(theta) * np.cos(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(theta)
    grid = pv.StructuredGrid(x, y, z)
    grid["Magnetic Field"] = data.flatten(order='F')
    return grid


def build_norm(data: np.ndarray, sym_vlim):
    if sym_vlim is None:
        return None
    return TwoSlopeNorm(vcenter=0.0, vmin=-float(sym_vlim), vmax=float(sym_vlim))


def prep_plot_settings(m: sunpy.map.GenericMap):
    """避免 SunPy 同时给 imshow 传 norm 和 vmin/vmax 导致冲突。"""
    m.plot_settings['vmin'] = None
    m.plot_settings['vmax'] = None


def main():
    parser = argparse.ArgumentParser(description="HMI PFSS (CEA synoptic) with VTK export")
    g = parser.add_mutually_exclusive_group(required=False)
    g.add_argument("--map", type=str, help="本地 HMI/GONG 同步图（CEA 或 CAR；TAN 会拒绝）")
    g.add_argument("--cr", type=int, help="Carrington Rotation 编号")
    g.add_argument("--time", type=str, help='观测时间，例如 "2024-05-10 09:07:30"')
    parser.add_argument("--nrho", type=int, default=35, help="径向网格点数")
    parser.add_argument("--rss", type=float, default=2.5, help="源表面半径 (Rsun)")
    parser.add_argument("--ridx", type=int, default=15, help="中间半径层索引")
    parser.add_argument("--seed_nlat", type=int, default=8, help="磁力线种子（纬向）数量")
    parser.add_argument("--seed_nlon", type=int, default=8, help="磁力线种子（经向）数量")
    parser.add_argument("--sym_vlim", type=float, default=None,
                        help="对称色标范围（G），例如 50 表示 ±50 G；不设则使用默认自适应")
    parser.add_argument("--outdir", type=str, default="outputs", help="输出目录")
    args = parser.parse_args()

    ensure_dir(args.outdir)

    # 1) 加载同步图（CEA）
    syn_map = load_hmi_synoptic_map(args)
    syn_map = finite_clean(syn_map)
    assert_cea(syn_map)

    print("[INFO] 同步图基本信息：")
    print("  Date-Obs:", syn_map.meta.get("DATE-OBS", "N/A"))
    print("  Shape   :", syn_map.data.shape)
    print("  CTYPE1/2:", syn_map.meta.get("CTYPE1", ""), "/", syn_map.meta.get("CTYPE2", ""))
    print("  Range   : %.2f .. %.2f (G)" % (np.nanmin(syn_map.data), np.nanmax(syn_map.data)))

    # 2) PFSS 输入与计算
    print("[INFO] 创建 PFSS 输入 ...")
    pfss_in = pfsspy.Input(syn_map, args.nrho, args.rss)

    # ---- 绘制输入磁场 ----
    norm_in = build_norm(pfss_in.map.data, args.sym_vlim)
    print("[INFO] 绘制输入磁场（CEA，同步图） ...")
    fig = plt.figure(figsize=(10, 8))
    ax = plt.subplot(projection=pfss_in.map)
    prep_plot_settings(pfss_in.map)
    if norm_in is not None:
        pfss_in.map.plot(cmap="RdBu_r", norm=norm_in)
    else:
        pfss_in.map.plot(cmap="RdBu_r")
    plt.colorbar(label='Br (G)')
    ax.set_title('HMI Input Radial Magnetic Field (CEA Synoptic)')
    set_axes_lims(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'hmi_input_field.png'), dpi=150)
    plt.close(fig)

    print("[INFO] 计算 PFSS 解 ...")
    pfss_out = pfsspy.pfss(pfss_in)

    # ---- 源表面 ----
    print("[INFO] 绘制源表面磁场 ...")
    ss_br = pfss_out.source_surface_br
    norm_ss = build_norm(ss_br.data, args.sym_vlim)
    fig = plt.figure(figsize=(10, 8))
    ax = plt.subplot(projection=ss_br)
    prep_plot_settings(ss_br)
    if norm_ss is not None:
        ss_br.plot(cmap="RdBu_r", norm=norm_ss)
    else:
        ss_br.plot(cmap="RdBu_r")
    ax.plot_coord(pfss_out.source_surface_pils[0])
    plt.colorbar(label='Br (G)')
    ax.set_title('Source Surface Radial Magnetic Field')
    set_axes_lims(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'source_surface_field.png'), dpi=150)
    plt.close(fig)

    # ---- 中间半径层 ----
    print("[INFO] 绘制中间半径层的 Br 切片 ...")
    ridx = max(0, min(args.ridx, pfss_out.grid.nr - 1))
    br = pfss_out.bc[0][:, :, ridx]
    br = sunpy.map.Map(br.T, pfss_out.source_surface_br.wcs)
    r = np.exp(pfss_out.grid.rc[ridx])
    norm_mid = build_norm(br.data, args.sym_vlim)
    fig = plt.figure(figsize=(10, 8))
    ax = plt.subplot(projection=br)
    prep_plot_settings(br)
    if norm_mid is not None:
        br.plot(cmap="RdBu_r", norm=norm_mid)
    else:
        br.plot(cmap="RdBu_r")
    plt.colorbar(label='Br (G)')
    ax.set_title(r'$B_r$ at r=%.2f $R_\odot$' % r)
    set_axes_lims(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'radial_field_at_height.png'), dpi=150)
    plt.close(fig)

    # 3) 磁力线追踪（3D） + VTK
    print("[INFO] 磁力线追踪 ...")
    tracer = tracing.FortranTracer()
    r0 = 1.2 * const.R_sun

    lat = np.linspace(-np.pi / 2, np.pi / 2, args.seed_nlat, endpoint=False) * u.rad
    lon = np.linspace(0, 2 * np.pi, args.seed_nlon, endpoint=False) * u.rad
    latm, lonm = np.meshgrid(lat, lon, indexing='ij')
    seeds = SkyCoord(lonm.ravel(), latm.ravel(), r0, frame=pfss_out.coordinate_frame)

    field_lines = tracer.trace(seeds, pfss_out)
    print(f"[INFO] 共追踪到 {len(field_lines)} 条磁力线")

    # 3D 可视化（Matplotlib）
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    fig = plt.figure(figsize=(12, 10))
    ax3d = fig.add_subplot(111, projection='3d')
    ax3d.set_xlabel('X (R_sun)')
    ax3d.set_ylabel('Y (R_sun)')
    ax3d.set_zlabel('Z (R_sun)')
    ax3d.set_title('HMI PFSS Magnetic Field Lines')

    points_list, lines_list, colors_list = [], [], []
    current_index = 0
    for fl in field_lines:
        if len(fl.coords) < 2:
            continue
        color = {0: 'black', -1: 'tab:blue', 1: 'tab:red'}.get(fl.polarity, 'gray')
        coords = fl.coords
        coords.representation_type = 'cartesian'
        x = (coords.x / const.R_sun).value
        y = (coords.y / const.R_sun).value
        z = (coords.z / const.R_sun).value
        ax3d.plot(x, y, z, color=color, linewidth=1)

        npts = len(x)
        if npts >= 2:
            points_list.append(np.column_stack([x, y, z]))
            lines_list.append(np.hstack(([npts], np.arange(current_index, current_index + npts))))
            if fl.polarity == 1:
                rgb = [255, 0, 0]
            elif fl.polarity == -1:
                rgb = [0, 0, 255]
            else:
                rgb = [128, 128, 128]
            colors_list.extend([rgb] * npts)
            current_index += npts

    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'hmi_3d_field_lines.png'), dpi=150)
    plt.close(fig)

    # 4) VTK 输出
    print("[INFO] 生成 VTK ...")
    try:
        photosphere_texture = create_surface_texture(syn_map, radius=1.0)
        photosphere_texture.save(os.path.join(args.outdir, "hmi_photosphere_magnetic_field.vtk"))
    except Exception as e:
        print("[WARN] 光球纹理 VTK 失败：", e)

    try:
        source_surface_texture = create_surface_texture(ss_br, radius=args.rss)
        source_surface_texture.save(os.path.join(args.outdir, "hmi_source_surface_magnetic_field.vtk"))
    except Exception as e:
        print("[WARN] 源表面纹理 VTK 失败：", e)

    try:
        sphere = pv.Sphere(radius=1.0, theta_resolution=64, phi_resolution=64)
        sphere.save(os.path.join(args.outdir, "hmi_sun_sphere.vtk"))
    except Exception as e:
        print("[WARN] 球体 VTK 失败：", e)

    if points_list:
        try:
            points = np.vstack(points_list)
            lines = np.hstack(lines_list).astype(np.int32)
            colors = np.array(colors_list, dtype=np.uint8)
            poly = pv.PolyData()
            poly.points = points
            poly.lines = lines
            poly["Colors"] = colors
            poly.save(os.path.join(args.outdir, "hmi_pfss_field_lines.vtk"))
        except Exception as e:
            print("[WARN] 磁力线 VTK 失败：", e)
    else:
        print("[WARN] 没有有效的磁力线可保存为 VTK。")

    print("=" * 60)
    print("完成！输出文件在：", os.path.abspath(args.outdir))
    print("- hmi_input_field.png")
    print("- source_surface_field.png")
    print("- radial_field_at_height.png")
    print("- hmi_3d_field_lines.png")
    print("- hmi_photosphere_magnetic_field.vtk")
    print("- hmi_source_surface_magnetic_field.vtk")
    print("- hmi_sun_sphere.vtk")
    print("- hmi_pfss_field_lines.vtk")


if __name__ == "__main__":
    main()
