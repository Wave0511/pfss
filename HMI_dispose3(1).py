# -*- coding: utf-8 -*-
"""
HMI Synoptic Br (CEA) → 与 HSOC 预览完全一致的绘图样式
修正点：
- 图标题：HMI Synoptic Br (CEA)
- 开窗阈值：固定为对称 ±25 G（可用 --vabs 改成其它数）
- 不做等角度纬向重采样；仅依据头信息判定南北，必要时 flipud
- 极区/缺测按“逐列（经度）边缘延拓 + 线性插值”补洞，避免 |lat|≥60° 空白
- 其余样式与 HSOC 对齐：RdBu_r、extent=(0,360,-90,90)、origin='lower'、对称色标、y刻度
"""

import os, argparse, warnings
import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt
import sunpy.map

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

def _log(msg):  print(f"[INFO] {msg}")
def _warn(msg): print(f"[WARN] {msg}")

# ---------- FITS 头兜底（不覆盖已有 Sine Latitude；补齐太阳几何） ----------
def _fix_meta_hmi(meta: dict) -> dict:
    m = dict(meta)
    if not m.get('CUNIT1'):
        m['CUNIT1'] = 'deg'
    # 若原本就是 "Sine Latitude" 不会被覆盖
    if not m.get('CUNIT2'):
        m['CUNIT2'] = 'deg'
    # 补太阳几何，避免 SunPy 的 INFO
    if 'RSUN_REF' not in m:
        m['RSUN_REF'] = 6.957e8
    if 'DSUN_OBS' not in m:
        m['DSUN_OBS'] = 1.495978707e11
    if 'RSUN_OBS' not in m:
        try:
            m['RSUN_OBS'] = (float(m['RSUN_REF']) / float(m['DSUN_OBS'])) * 206265.0
        except Exception:
            m['RSUN_OBS'] = 959.63
    return m

def load_hmi_map(path: str) -> sunpy.map.GenericMap:
    mm = sunpy.map.Map(path)
    try:
        mm = sunpy.map.Map(mm.data, _fix_meta_hmi(mm.meta))
    except Exception as e:
        _warn(f"头信息修补失败，用原头继续：{e}")
    data = np.array(mm.data, dtype=np.float64)
    # 不把 NaN 置 0；统一为 NaN，后续用“逐列补洞”处理
    data[~np.isfinite(data)] = np.nan
    return sunpy.map.Map(data, mm.meta)

# ---------- 仅用于朝向判定的纬度（不做重采样） ----------
def lat_from_header_sine(meta: dict, ny: int) -> np.ndarray:
    y = np.arange(ny, dtype=float) + 1.0  # FITS 行号从 1
    crpix2 = float(meta.get('CRPIX2', 1.0))
    cdelt2 = float(meta.get('CDELT2', 2.0 / max(ny, 1)))  # 典型值 2/nlat
    crval2 = float(meta.get('CRVAL2', -1.0))
    sine_lat = (y - crpix2) * cdelt2 + crval2
    sine_lat = np.clip(sine_lat, -1.0, 1.0)
    return np.degrees(np.arcsin(sine_lat))

def ensure_south_at_bottom(arr: np.ndarray, lat_deg: np.ndarray):
    """imshow(origin='lower') 时 arr[0,:] 在底部；确保底部为南极（-90°）。"""
    if lat_deg[0] > lat_deg[-1]:
        arr = np.flipud(arr)
        lat_deg = lat_deg[::-1]
    return arr, lat_deg

# ---------- 逐列补洞：边缘延拓 + 线性插值 ----------
def fill_nans_by_column(data: np.ndarray) -> np.ndarray:
    out = data.copy()
    nlat, nlon = out.shape
    for j in range(nlon):
        col = out[:, j]
        idx = np.where(np.isfinite(col))[0]
        if idx.size == 0:
            out[:, j] = 0.0
            continue
        first, last = idx[0], idx[-1]
        if first > 0:
            out[:first, j] = col[first]
        if last < nlat - 1:
            out[last + 1:, j] = col[last]
        gaps = np.where(np.diff(idx) > 1)[0]
        for g in gaps:
            a, b = idx[g], idx[g + 1]
            ya, yb = col[a], col[b]
            gap = b - a
            out[a + 1:b, j] = ya + (yb - ya) * (np.arange(1, gap) / float(gap))
    return out

# ---------- 绘图（与 HSOC 风格一致；标题为 HMI；阈值固定 ±vabs） ----------
def plot_hmi_style(
    m: sunpy.map.GenericMap,
    out_dir: str,
    stem: str,
    dpi: int = 150,
    vabs: float = 25.0,
    gap_fill: bool = True,
):
    data = np.array(m.data, dtype=np.float64)
    ny, nx = data.shape

    # 1) 仅判定南北朝向
    unit2 = str(m.meta.get('CUNIT2', '')).lower()
    if 'sine' in unit2:
        lat_deg = lat_from_header_sine(m.meta, ny)
    else:
        lat_deg = np.linspace(-90.0, 90.0, ny)
    data, lat_deg = ensure_south_at_bottom(data, lat_deg)

    # 2) 极区/缺测补洞
    if gap_fill:
        data = fill_nans_by_column(data)

    # 3) 固定对称阈值 ±vabs（你要求：25 G）
    vmin_plot, vmax_plot = -float(vabs), float(vabs)

    # 4) 绘制
    plt.figure(figsize=(12, 4), dpi=dpi)
    plt.imshow(
        data,
        origin="lower",
        extent=(0, 360, -90, 90),
        aspect="auto",
        cmap="RdBu_r",
        vmin=vmin_plot,
        vmax=vmax_plot,
    )
    plt.colorbar(label="Br (gauss)")
    plt.xlabel("Carrington Longitude (deg)")
    plt.ylabel("Latitude (deg)")
    plt.yticks([-90, -60, -30, 0, 30, 60, 90])
    plt.title("HMI Synoptic Br (CEA)")  # ← 标题改为 HMI
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, f"{stem}_synoptic_hmi_style.png")
    plt.savefig(png, dpi=dpi)
    _log(f"[SAVE] {png}")
    plt.close()

def main():
    ap = argparse.ArgumentParser(description="HMI → HSOC 风格绘图（标题HMI；阈值固定±25G）")
    ap.add_argument("--map", type=str, default=None, help="HMI Synoptic Br (CEA) FITS；留空弹窗选择")
    ap.add_argument("--out", type=str, default="./vtk_out", help="输出目录")
    ap.add_argument("--downsample", type=int, default=1, help="整图降采样系数（>=1）")
    ap.add_argument("--no-gap-fill", dest="no_gap_fill", action="store_true", help="关闭极区/缺测的逐列补洞")
    ap.add_argument("--vabs", type=float, default=25.0, help="对称色标范围 [-vabs, +vabs]（默认25）")
    ap.add_argument("--quiet", action="store_true", help="静默 SunPy mapbase INFO")
    args = ap.parse_args()

    fits_path = args.map
    if not fits_path:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk(); root.withdraw(); root.update()
            fits_path = filedialog.askopenfilename(
                title="选择 HMI Synoptic Br (CEA) FITS",
                filetypes=[("FITS", "*.fits;*.fit"), ("All files", "*.*")]
            )
            root.destroy()
        except Exception:
            fits_path = input("输入 FITS 路径：").strip('"').strip()
    if not fits_path or not os.path.isfile(fits_path):
        raise SystemExit("未选择有效 FITS。")

    if args.quiet:
        import logging
        logging.getLogger("sunpy.map.mapbase").setLevel(logging.WARNING)

    m = load_hmi_map(fits_path)

    # 可选整图降采样（仅显示提速，不改变样式）
    if args.downsample and args.downsample > 1:
        ny, nx = m.data.shape
        m = m.resample([max(2, ny // args.downsample), max(2, nx // args.downsample)] * u.pix)

    stem = os.path.splitext(os.path.basename(fits_path))[0]
    plot_hmi_style(
        m,
        args.out,
        stem,
        dpi=150,
        vabs=args.vabs,                 # ← 默认 25
        gap_fill=(not args.no_gap_fill) # ← 默认开启补洞
    )

if __name__ == "__main__":
    main()
