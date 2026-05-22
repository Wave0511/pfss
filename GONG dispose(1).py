# -*- coding: utf-8 -*-
"""
GONG zqs 综合磁图查看器（GUI 版）

功能：
    1. 运行脚本后弹出对话框，让你自己选择一张 GONG zqs FITS 文件
    2. 读取该 FITS，按 Carrington 经度 0–360°、纬度 -90°–90° 直接画图
    3. 颜色范围固定在 ±25 G，窗口直接弹出显示，不保存 PNG

用法（在有 astropy/sunpy/matplotlib 的环境里）：
    python gong_synoptic_viewer_gui.py
"""

import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt

import tkinter as tk
from tkinter import filedialog, messagebox


def _log(msg):
    print(f"[INFO] {msg}")


def choose_fits_file():
    """弹出对话框选择单个 FITS 文件。"""
    root = tk.Tk()
    root.withdraw()   # 不显示主窗口
    root.update()

    fname = filedialog.askopenfilename(
        title="请选择 GONG 综合磁图（zqs）FITS 文件",
        filetypes=[
            ("FITS files", "*.fits *.fits.gz"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()

    if not fname:
        raise SystemExit("未选择文件，程序退出。")
    return fname


def load_first_2d_hdu(path):
    """
    打开 FITS，返回第一个 2D 图像平面的数据和头。
    适配大多数 GONG zqs 文件。
    """
    with fits.open(path, memmap=False) as hdul:
        hdu = None
        for h in hdul:
            if h.data is not None and h.data.ndim == 2:
                hdu = h
                break
        if hdu is None:
            raise ValueError("FITS 文件中没有找到二维图像平面。")
        data = np.array(hdu.data, dtype=float)
        hdr = hdu.header
    return data, hdr


def show_gong_synoptic(data, hdr, vmax=25.0):
    """
    以 HSOC 一致的风格展示 GONG 综合磁图：
    - 经度 0–360°
    - 纬度 -90°–90°
    - 颜色范围 ±vmax（默认 25 G）
    """
    ny, nx = data.shape

    # 经度范围：对 zqs 来说通常就是 0–360，这里直接固定为 0–360°
    lon_min, lon_max = 0.0, 360.0

    # 纬度：原始是 sin(lat) CEA 栅格，这里简单展示为 -90°–90°
    lat_min, lat_max = -90.0, 90.0

    extent = (lon_min, lon_max, lat_min, lat_max)
    vmax = float(vmax)

    plt.figure(figsize=(12, 4), dpi=150)

    plt.imshow(
        data,
        origin="lower",        # 让数组第 0 行对应南极，和 HSOC/HMI 一致
        extent=extent,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    plt.colorbar(label="Br (G)")

    plt.xlabel("Carrington Longitude (deg)")
    plt.ylabel("Latitude (deg)")
    title = hdr.get("OBJECT", "GONG Synoptic Br")
    cr = hdr.get("CAR_ROT", None)
    if cr is not None:
        plt.title(f"{title}  (CR {cr})")
    else:
        plt.title(title)

    plt.tight_layout()
    plt.show()


def main():
    # 1. 选择 FITS 文件
    fname = choose_fits_file()
    _log(f"选择的文件：{fname}")

    # 2. 加载数据
    try:
        data, hdr = load_first_2d_hdu(fname)
    except Exception as e:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("读取 FITS 失败", f"{fname}\n\n错误信息：\n{e}")
        root.destroy()
        raise SystemExit(1)

    # 3. 弹出窗口显示综合磁图（不开 PNG 保存）
    show_gong_synoptic(data, hdr, vmax=25.0)


if __name__ == "__main__":
    main()
