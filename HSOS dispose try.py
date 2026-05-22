# -*- coding: utf-8 -*-
"""
Quick-look viewer for HSOS full-disk magnetogram FIT(S) files.

说明：
--------------------------------
1. 兼容 NumPy 2.0：不再使用 ndarray.newbyteorder()，只保留 byteswap()。
2. 假定 HSOS 原始数据是两帧偏振强度（≈ I+V 和 I−V）：
      frame0 ~ I + V
      frame1 ~ I - V
   则：
      连续谱  cont ≈ (frame0 + frame1) / 2
      磁场    mag  ≈ (frame0 - frame1) / 2
3. 为了和参考磁图方向一致，对 cont 和 mag 都做了一次
   水平翻转 np.fliplr(...)，修正镜像问题。
4. 磁场色标范围默认“自动”：取 |B| 的 99% 分位 vmax，然后用 [-vmax, +vmax]。
   你也可以通过 --vabs 手动指定，例如 --vabs 50 表示 [-50, 50]。
"""

import os
import argparse

import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt


# ------------------------ 工具函数 ------------------------ #

def _log(msg):
    print(f"[INFO] {msg}")


def idl_tvscl(image, low_perc=1.0, high_perc=99.0):
    """模仿 IDL TVSCL：
    - 使用百分位 [low_perc, high_perc] 做线性缩放
    - 返回缩放到 [0,1] 的数组，NaN 保持 NaN
    """
    img = np.array(image, dtype=np.float64)
    mask = np.isfinite(img)
    if not mask.any():
        return np.zeros_like(img, dtype=float)

    vmin, vmax = np.percentile(img[mask], [low_perc, high_perc])
    if vmax <= vmin:
        vmax = vmin + 1e-6

    out = (img - vmin) / (vmax - vmin)
    out = np.clip(out, 0.0, 1.0)
    out[~mask] = np.nan
    return out


def read_hsos_fits(path, do_byteswap=True, mag_mode="diff"):
    """读取 HSOS FIT(S) 文件，并做大小端修正 + 连续谱/磁场拆分。

    参数
    ----
    path : str
        FIT(S) 文件路径。
    do_byteswap : bool
        是否对数据执行 byteswap()（HSOS 常见问题）。
    mag_mode : {"diff", "slice1"}
        "diff"   : 使用两帧差分求磁场：
                    cont = (f0 + f1) / 2
                    mag  = (f0 - f1) / 2
        "slice1" : 直接把第二帧当磁场：
                    cont = f0
                    mag  = f1

    返回
    ----
    cont : 2D 连续谱图（已经做过水平翻转）
    mag  : 2D 磁场图（已经做过水平翻转）
    hdr  : FITS header
    """
    _log(f"Reading: {path}")
    # ignore_missing_end=True 用来容忍文件末尾缺失一点填充块
    with fits.open(path, ignore_missing_end=True) as hdul:
        hdu = hdul[0]
        data_raw = hdu.data
        hdr = hdu.header

    _log(f"  original shape = {data_raw.shape}, dtype = {data_raw.dtype}")

    # ---- 大小端处理（兼容 NumPy 2.0：只用 byteswap） ----
    if do_byteswap:
        # byteswap() 会返回一个新数组，同时翻转 dtype 的 byteorder
        data = data_raw.byteswap()
        _log("  applied byteswap()")
    else:
        data = np.array(data_raw, copy=False)
        _log("  (no byteswap applied)")

    # 统一成 float32 便于后续处理
    data = data.astype(np.float32, copy=False)
    _log(f"  final dtype = {data.dtype}")

    # ---- 拆分 / 组合连续谱 & 磁场 ----
    if data.ndim == 3:
        # 常见情况： (2, ny, nx) 或 (ny, nx, 2)
        if data.shape[0] == 2:
            f0 = data[0, :, :]
            f1 = data[1, :, :]
        elif data.shape[-1] == 2:
            f0 = data[:, :, 0]
            f1 = data[:, :, 1]
        else:
            raise ValueError(f"Unexpected 3D shape: {data.shape}")

        if mag_mode == "diff":
            # 连续谱 ~ 两帧平均；磁场 ~ 两帧差的一半
            cont = 0.5 * (f0 + f1)
            mag = 0.5 * (f0 - f1)
        elif mag_mode == "slice1":
            cont = f0
            mag = f1
        else:
            raise ValueError(f"Unknown mag_mode: {mag_mode}")
    elif data.ndim == 2:
        # 只有一帧：当作连续谱，磁场置 None
        cont = data
        mag = None
    else:
        raise ValueError(f"Unexpected data ndim = {data.ndim}")

    # ---- 水平翻转，修正“镜像”问题 ----
    cont = np.fliplr(cont)
    if mag is not None:
        mag = np.fliplr(mag)

    _log(f"  cont shape = {cont.shape}, mag shape = {None if mag is None else mag.shape}")
    return cont, mag, hdr


def make_header_text(header, max_lines=40):
    """把 FITS header 转成多行字符串，方便在图上显示。"""
    lines = []
    for card in header.cards:
        s = card.image  # "KEY = VALUE / COMMENT"
        lines.append(s)

    if len(lines) > max_lines:
        lines = lines[:max_lines] + ["... (truncated)"]

    return "".join(line + "\n" for line in lines)


# ------------------------ 主绘图函数 ------------------------ #

def plot_hsos_quicklook(fpath, do_byteswap=True, vabs=None, mag_mode="diff"):
    cont, mag, hdr = read_hsos_fits(fpath, do_byteswap=do_byteswap, mag_mode=mag_mode)

    # figure 标题：波长 + 观测时间
    wav = hdr.get("WAVELNTH", "")
    date_obs = hdr.get("STARTOBS", hdr.get("DATE-OBS", ""))
    suptitle = f"{wav} | {date_obs}"

    fig = plt.figure(figsize=(12, 5))
    fig.suptitle(suptitle, fontsize=12)

    # 布局：左图、右图、右侧 header
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.8])

    # ---------- 左：连续谱 ----------
    ax1 = fig.add_subplot(gs[0, 0])
    cont_tvscl = idl_tvscl(cont, low_perc=1.0, high_perc=99.0)
    ax1.imshow(cont_tvscl, cmap="gray", origin="lower")
    ax1.set_title("Continuum Intensity (IDL-like TVSCL)")
    ax1.set_xticks([])
    ax1.set_yticks([])

    # ---------- 中：磁场 ----------
    ax2 = fig.add_subplot(gs[0, 1])

    if mag is not None:
        # 如果 vabs=None，则自动取 |B| 的 99% 分位数
        if vabs is None:
            vmax = np.nanpercentile(np.abs(mag), 99.0)
        else:
            vmax = float(vabs)

        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 1.0

        im2 = ax2.imshow(mag, cmap="gray", origin="lower",
                         vmin=-vmax, vmax=vmax)
        ax2.set_title(f"Magnetic Field (TVSCL stretched, ±{vmax:.1f})")
        ax2.set_xticks([])
        ax2.set_yticks([])

        cbar = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        cbar.set_label("Magnetic field (arb. units)")
    else:
        ax2.text(0.5, 0.5, "No magnetic frame\n(found only one slice)",
                 ha="center", va="center", fontsize=10)
        ax2.set_axis_off()

    # ---------- 右：FITS Header ----------
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_title("FITS Header", fontsize=10)
    ax3.axis("off")
    header_str = make_header_text(hdr, max_lines=40)
    ax3.text(0.0, 1.0, header_str,
             va="top", ha="left",
             fontsize=8, family="monospace")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


# ------------------------ 命令行入口 ------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description="HSOS full-disk FIT(S) quick-look viewer (with endian fix, Stokes-diff mag)."
    )
    parser.add_argument("fitsfile", nargs="?",
                        help="HSOS FIT(S) file path (*.fit or *.fits)")
    parser.add_argument("--no-swap", action="store_true",
                        help="不要做 byteswap（一般不要用，除非确认文件本身是标准大端 FITS）")
    parser.add_argument(
        "--vabs", type=float, default=None,
        help="磁场色标绝对值范围，例如 50 表示 [-50, 50]；默认自动按 99%% 分位数"
    )
    parser.add_argument(
        "--mag-mode", choices=["diff", "slice1"], default="diff",
        help="磁场获取方式：diff=(f0-f1)/2，slice1=直接用第二帧"
    )

    args = parser.parse_args()

    fpath = args.fitsfile

    # 如果命令行没给文件，就弹窗选一个
    if not fpath:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.update()
            fpath = filedialog.askopenfilename(
                title="选择 HSOS FIT(S) 文件",
                filetypes=[("HSOS FITS", "*.fit *.fits"),
                           ("All files", "*.*")]
            )
            root.destroy()
        except Exception:
            fpath = input("输入 HSOS FIT(S) 文件路径：").strip('"').strip()

    if not fpath or not os.path.isfile(fpath):
        raise SystemExit("未选择有效的 FIT(S) 文件。")

    plot_hsos_quicklook(
        fpath,
        do_byteswap=(not args.no_swap),
        vabs=args.vabs,
        mag_mode=args.mag_mode,
    )


if __name__ == "__main__":
    main()
