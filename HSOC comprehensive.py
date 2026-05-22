# -*- coding: utf-8 -*-
"""
HSOC 全日面快照 → Carrington 综合磁图（Br, CEA）
- 自动从快照（无/弱 WCS）估算圆盘中心/半径、像素尺度（arcsec/pix）
- HPC -> HGS -> Carrington，经 SunPy 完成坐标变换
- LoS → Br 径向校正：Br = Blos / mu，mu = sqrt(1 - (rho/RS)^2)
- 加权：中心经线高斯权 sigma_lon × mu
- 目标网格：经度均匀；纬向为 CEA（sin(lat) 等步长）
- 输出：单扩展 FITS（float32，带完整 WCS），可直接用于 PFSS

直接运行（已内置默认路径）；如需临时覆盖，命令后追加参数：
python "HSOC comprehensive.py" --input_dir "D:\pfss2\2200-2230\calibration_2200_20180127_20180223" --out_fits "2200_out\out.fits"
"""

import os
import glob
import argparse
import warnings
import numpy as np
from astropy.io import fits
from astropy.time import Time
import astropy.units as u
import matplotlib.pyplot as plt

from sunpy.coordinates import frames, sun
from astropy.coordinates import SkyCoord

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ======== USER DEFAULTS: 直接改这里即可（Windows 请保留 r"..." 原始字符串） ========
DEFAULT_INPUT_DIR   = r"./hsoc_synoptic_br_cea.fits"               # 多张 HSOC 快照的文件夹
DEFAULT_OUT_FITS    = r"hsoc_out" # 输出综合磁图
DEFAULT_PREVIEW     = r"D:\Documents\Desktop\PFSS（2）\hsoc_synoptic_br_cea.png"  # 可选：预览 PNG
DEFAULT_NLON        = 3600
DEFAULT_NLAT        = 720
DEFAULT_SIGMA_LON   = 4.0
DEFAULT_MU_MIN      = 0.2
DEFAULT_LON_RULE    = "add"   # 若经度整体偏移，改成 "sub" 试试
DEFAULT_INVERT_LAT  = False   # 若南北颠倒，改 True
DEFAULT_INVERT_LON  = False   # 若东西方向反，改 True
# ============================================================================

# ------------------------- 小工具 -------------------------
def _log(msg):  print(f"[INFO] {msg}")
def _warn(msg): print(f"[WARN] {msg}")
def _err(msg):  print(f"[ERROR] {msg}")

def _ascii(s):
    """确保写入 FITS 头的字符串为 ASCII（丢弃非 ASCII 字符）。"""
    return str(s).encode("ascii", "ignore").decode("ascii")

# ------------------------- FITS 与时间 -------------------------
def _first_not_none(d, keys, default=None):
    for k in keys:
        if k in d and d[k] not in (None, "", " "):
            return d[k]
    return default

def _read_fits(path):
    with fits.open(path, memmap=False) as hdul:
        hdu = None
        for h in hdul:
            if h.data is not None and h.data.ndim == 2:
                hdu = h; break
        if hdu is None:
            raise ValueError("没有找到二维图像平面的HDU")
        data = np.array(hdu.data, dtype=np.float64)
        hdr = dict(hdu.header)
    return data, hdr

def _get_obs_time(header):
    t = _first_not_none(header, ["DATE-OBS","DATE_OBS","STARTOBS","STARTTIME","TIME-OBS","DATE"], None)
    if t is None:
        raise ValueError("FITS 头缺少观测时间（DATE-OBS/STARTOBS 等）")
    return Time(str(t).replace("T"," "), scale="utc")

# ------------------------- 圆盘与尺度估计 -------------------------
def _estimate_center_radius_from_mask(data):
    """从非 NaN 区域估算太阳圆盘的中心与半径（像素）。"""
    m = np.isfinite(data)
    if m.sum() < 1000:
        raise ValueError("有效像素太少，无法估计圆盘")
    ys, xs = np.nonzero(m)
    cy = float(np.median(ys))
    cx = float(np.median(xs))
    r_est = 0.5 * max(xs.max() - xs.min(), ys.max() - ys.min())
    r_edges = np.sqrt((xs - cx)**2 + (ys - cy)**2)
    r = float(np.percentile(r_edges, 99.7))
    r = 0.5*(r + r_est)
    return cx, cy, r

def _pixel_scale_arcsec_per_pix(t_obs, r_pix, rsun_arcsec=None):
    """利用观测时刻太阳视角半径与像素半径，估计 arcsec/pix。"""
    if rsun_arcsec is None:
        rsun_arcsec = sun.angular_radius(t_obs).to_value(u.arcsec)
    if r_pix <= 1:
        raise ValueError("估计的像素半径过小")
    return float(rsun_arcsec / r_pix)

# ------------------------- 平面旋转 -------------------------
def _rotate_xy(x, y, angle_deg):
    """按角度（度）逆时针旋转 x,y（数学正向）"""
    a = np.deg2rad(angle_deg)
    ca, sa = np.cos(a), np.sin(a)
    xr = ca*x - sa*y
    yr = sa*x + ca*y
    return xr, yr

# ------------------------- 单帧累加到综合图 -------------------------
def _accumulate_snapshot_to_synoptic(
    data, header, accum, weights,        # 目标二维数组（nlat, nlon）
    lon_edges_deg, sinlat_edges,         # 目标栅格边界
    sigma_lon_deg=4.0, mu_min=0.2,
    invert_lat=False, invert_lon=False,
    lon_rule="add"  # "add": CarrLon = L0 + lon_hgs；"sub": CarrLon = L0 - lon_hgs
):
    ny_img, nx_img = data.shape
    t_obs = _get_obs_time(header)

    # 观测几何：P0/L0 与太阳视角半径（arcsec）
    P0  = sun.P(t_obs).to_value(u.deg)
    L0  = sun.L0(t_obs).to_value(u.deg)
    RS  = sun.angular_radius(t_obs).to_value(u.arcsec)

    # 圆盘几何（中心、像素半径、像素角尺度）
    cx = header.get("CRPIX1", None)
    cy = header.get("CRPIX2", None)
    r_pix = None
    if cx is None or cy is None:
        cx, cy, r_pix = _estimate_center_radius_from_mask(data)
    else:
        if "RSUN" in header and header["RSUN"] and header["RSUN"] > 10:
            r_pix = float(header["RSUN"])
        else:
            _, _, r_pix = _estimate_center_radius_from_mask(data)

    # 像素角尺度
    if "CDELT1" in header and str(header.get("CUNIT1","")).lower().startswith("arcsec"):
        pixscale = float(header["CDELT1"])
    else:
        pixscale = _pixel_scale_arcsec_per_pix(t_obs, r_pix, RS)

    # 构建像素网格坐标（单位 arcsec；x右正，y上正）
    j = np.arange(nx_img)
    i = np.arange(ny_img)
    x = (j[None,:] - cx) * pixscale            # arcsec
    y = (cy - i[:,None]) * pixscale            # arcsec（图像行向下为+，因此取反）

    # 滚转角：若头有 CROTA2，就以其对齐天球北；再减去 P0，使 y 指向太阳北
    crota2 = float(header.get("CROTA2", 0.0))
    x, y = _rotate_xy(x, y, angle_deg=(crota2 - P0))

    # 有效像素掩膜：有限且在太阳圆内
    rho = np.sqrt(x*x + y*y)                     # arcsec
    mask = np.isfinite(data) & (rho <= RS*1.001)
    if mask.sum() == 0:
        _warn("此帧没有有效太阳圆内像素，跳过。")
        return

    # LoS → Br：mu = sqrt(1 - (rho/RS)^2)
    mu = np.sqrt(np.maximum(0.0, 1.0 - (rho/RS)**2))
    mask = mask & (mu >= float(mu_min))

    # HPC 坐标（observer=Earth）
    hpc = SkyCoord(
        Tx=(x[mask] * u.arcsec),
        Ty=(y[mask] * u.arcsec),
        frame=frames.Helioprojective(observer="earth", obstime=t_obs)
    )

    # 转到 HGS
    hgs = hpc.transform_to(frames.HeliographicStonyhurst(obstime=t_obs))
    lat_deg = hgs.lat.to_value(u.deg)            # [-90, 90]
    lon_deg = hgs.lon.to_value(u.deg)            # 相对中心经线

    if invert_lat:
        lat_deg = -lat_deg
    if invert_lon:
        lon_deg = -lon_deg

    # Carrington 经度（0..360）
    if lon_rule.lower().startswith("sub"):
        carr_lon = (L0 - lon_deg) % 360.0
    else:
        carr_lon = (L0 + lon_deg) % 360.0

    # 目标栅格大小
    nlon = len(lon_edges_deg) - 1
    nlat = len(sinlat_edges) - 1
    dlon = 360.0 / nlon

    # CEA 纬向：用 sin(lat) 等步长
    sinlat = np.sin(np.deg2rad(lat_deg))
    y_float = (sinlat - (-1.0)) / (2.0 / nlat)       # [0, nlat)
    y0 = np.clip(np.floor(y_float).astype(int), 0, nlat-1)
    y1 = np.clip(y0 + 1, 0, nlat-1)
    ty = np.clip(y_float - y0, 0.0, 1.0)             # 上下插值系数

    # 经度最近邻分箱（可扩展为左右双线性）
    x_idx = np.floor(carr_lon / dlon).astype(int)
    x_idx = np.clip(x_idx, 0, nlon-1)

    # 权重：中心经线高斯 × mu
    w_cm = np.exp(-0.5 * (lon_deg / float(sigma_lon_deg))**2)
    w = w_cm * mu[mask]

    # 径向校正 Br
    br = (data[mask] / np.maximum(mu[mask], 1e-3)).astype(np.float64)

    # 累加到两个相邻纬带（仅纬向双线性）
    ny, nx = accum.shape
    flat_idx0 = (y0 * nx + x_idx).ravel()
    flat_idx1 = (y1 * nx + x_idx).ravel()

    contrib0 = br * (1.0 - ty) * w
    contrib1 = br * (ty)         * w
    w0 = (1.0 - ty) * w
    w1 = (ty)         * w

    np.add.at(accum.ravel(),   flat_idx0, contrib0)
    np.add.at(weights.ravel(), flat_idx0, w0)
    np.add.at(accum.ravel(),   flat_idx1, contrib1)
    np.add.at(weights.ravel(), flat_idx1, w1)

# ------------------------- 主构建函数 -------------------------
def build_synoptic_from_dir(
    input_dir, out_fits, nlon=3600, nlat=720,
    sigma_lon=4.0, mu_min=0.2,
    preview_png=None,
    invert_lat=False, invert_lon=False,
    lon_rule="add",      # or "sub"
    file_glob="*.fits"
):
    paths = sorted(glob.glob(os.path.join(input_dir, file_glob)))
    if not paths:
        raise SystemExit(f"在输入目录未找到 FITS 快照：{input_dir}")

    _log(f"共发现 {len(paths)} 个快照")
    # 目标栅格边界
    lon_edges = np.linspace(0.0, 360.0, nlon+1)
    sinlat_edges = np.linspace(-1.0, 1.0, nlat+1)

    accum   = np.zeros((nlat, nlon), dtype=np.float64)
    weights = np.zeros((nlat, nlon), dtype=np.float64)

    for k, p in enumerate(paths, 1):
        try:
            data, hdr = _read_fits(p)
            _log(f"[{k}/{len(paths)}] {os.path.basename(p)}  shape={data.shape}")
            _accumulate_snapshot_to_synoptic(
                data, hdr, accum, weights,
                lon_edges, sinlat_edges,
                sigma_lon_deg=sigma_lon, mu_min=mu_min,
                invert_lat=invert_lat, invert_lon=invert_lon,
                lon_rule=lon_rule
            )
        except Exception as e:
            _warn(f"跳过 {os.path.basename(p)}：{e}")

    # 归一化
    with np.errstate(invalid="ignore", divide="ignore"):
        syn = accum / weights
    syn[np.logical_not(np.isfinite(syn))] = np.nan

    # 写 FITS（CRLN-CEA × CRLT-CEA）—— 仅写 ASCII 到头
    h = fits.Header()
    h["SIMPLE"]  = True
    h["BITPIX"]  = -32
    h["NAXIS"]   = 2
    h["NAXIS1"]  = nlon
    h["NAXIS2"]  = nlat

    # 经度轴：degree
    h["CTYPE1"]  = _ascii("CRLN-CEA")
    h["CUNIT1"]  = _ascii("degree")
    h["CRPIX1"]  = 1.0
    h["CRVAL1"]  = 0.0
    h["CDELT1"]  = 360.0 / nlon

    # 纬度轴：Sine Latitude（CEA）
    h["CTYPE2"]  = _ascii("CRLT-CEA")
    h["CUNIT2"]  = _ascii("Sine Latitude")
    h["CRPIX2"]  = 1.0
    h["CRVAL2"]  = -1.0
    h["CDELT2"]  = 2.0 / nlat

    h["BUNIT"]   = _ascii("gauss")
    h["ORIGIN"]  = _ascii("HSOC snapshots -> synoptic (Br) via SunPy")
    h["HISTORY"] = _ascii("LoS->Br using mu; weighted by exp(-(lon_cm)^2/(2*sigma^2)) * mu")
    h["COMMENT"] = _ascii("Carrington longitude x CEA sine-lat grid")

    # 为了匹配很多 PFSS 脚本：行0对应 sinlat=-1（南极），行末对应 +1（北极）
    syn_to_write = np.flipud(syn).astype(np.float32)

    # 确保输出目录存在
    out_dir = os.path.dirname(out_fits)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    fits.PrimaryHDU(data=syn_to_write, header=h).writeto(out_fits, overwrite=True)
    _log(f"[SAVE] {out_fits}")

    # 预览图
    if preview_png:
        prev_dir = os.path.dirname(preview_png)
        if prev_dir and not os.path.exists(prev_dir):
            os.makedirs(prev_dir, exist_ok=True)

        lat_ticks = np.array([-90,-60,-30,0,30,60,90])
        extent = (0, 360, -90, 90)

        plt.figure(figsize=(12,4), dpi=150)
        vmax = np.nanpercentile(np.abs(syn_to_write), 99)
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = np.nanmax(np.abs(syn_to_write)) or 1.0
        plt.imshow(syn_to_write, origin="lower", extent=extent, aspect="auto",
                   cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        plt.colorbar(label="Br (gauss)")
        plt.xlabel("Carrington Longitude (deg)")
        plt.ylabel("Latitude (deg)")
        plt.yticks(lat_ticks)
        plt.title("HSOC Synoptic Br (CEA)")
        plt.tight_layout()
        plt.savefig(preview_png, dpi=150)
        plt.close()
        _log(f"[SAVE] {preview_png}")

# ------------------------- CLI（含默认路径） -------------------------
def main():
    ap = argparse.ArgumentParser(description="HSOC 快照合成卡林顿综合磁图（Br, CEA）")
    # 不再 required，给出默认值（就是上面写死的路径）
    ap.add_argument("--input_dir",   type=str, default=DEFAULT_INPUT_DIR, help="包含 HSOC 快照的文件夹")
    ap.add_argument("--out_fits",    type=str, default=DEFAULT_OUT_FITS,  help="输出综合磁图 FITS 路径")
    ap.add_argument("--preview_png", type=str, default=DEFAULT_PREVIEW,   help="（可选）预览 PNG 路径")
    ap.add_argument("--nlon",        type=int, default=DEFAULT_NLON,      help="经度像素数")
    ap.add_argument("--nlat",        type=int, default=DEFAULT_NLAT,      help="纬向像素数（CEA）")
    ap.add_argument("--sigma_lon",   type=float, default=DEFAULT_SIGMA_LON, help="中心经线高斯权 sigma（度）")
    ap.add_argument("--mu_min",      type=float, default=DEFAULT_MU_MIN,    help="最小 mu（丢弃边缘）")
    ap.add_argument("--invert_lat",  action="store_true", default=DEFAULT_INVERT_LAT, help="若南北颠倒")
    ap.add_argument("--invert_lon",  action="store_true", default=DEFAULT_INVERT_LON, help="若东西反")
    ap.add_argument("--lon_rule",    type=str, default=DEFAULT_LON_RULE, choices=["add","sub"],
                    help="CarrLon = L0 (+|-) lon_hgs；经度不对时切换")
    args = ap.parse_args()

    build_synoptic_from_dir(
        input_dir=args.input_dir,
        out_fits=args.out_fits,
        nlon=int(args.nlon), nlat=int(args.nlat),
        sigma_lon=float(args.sigma_lon),
        mu_min=float(args.mu_min),
        preview_png=args.preview_png,
        invert_lat=bool(args.invert_lat),
        invert_lon=bool(args.invert_lon),
        lon_rule=args.lon_rule
    )

if __name__ == "__main__":
    main()
