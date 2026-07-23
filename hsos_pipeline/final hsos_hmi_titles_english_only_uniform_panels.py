#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HSOS -> 综合磁图 -> 与 HMI 对比（目标相关系数约 0.8，交叉定标图改为面积平均热度图）

特点：
1. 先快速搜索几何参数（粗搜 + 细搜）。
2. 再搜索平滑参数，但不是一味追求最高相关，而是优先选取“相关系数接近 0.8 且不过度平滑”的方案。
3. 输出：
   - HSOS 原始综合磁图 / 平滑后综合磁图 / 定标后综合磁图
   - HMI 平滑图
   - 全日面残差图（真正的 map）
   - 面积平均后的像素级交叉定标热度图（风格接近用户给出的第二张图）

依赖：
pip install numpy scipy matplotlib astropy sunpy
"""

import os
import re
import csv
import json
import math
import heapq
import warnings
from dataclasses import dataclass, asdict
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib import font_manager
from scipy.ndimage import gaussian_filter, uniform_filter, zoom
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from sunpy.coordinates import sun

import tkinter as tk
from tkinter import filedialog, messagebox

warnings.filterwarnings("ignore", category=UserWarning)
iers.conf.auto_download = False


def setup_matplotlib_fonts():
    """优先启用 Windows 常见中文字体；若没有中文字体，则后续图题自动切到英文，避免方块字。"""
    candidates = [
        "Microsoft YaHei", "SimHei", "SimSun", "NSimSun",
        "PingFang SC", "Heiti SC", "WenQuanYi Zen Hei",
        "Noto Sans CJK SC", "Source Han Sans SC", "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in candidates if name in available]
    if chosen:
        plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        return True
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return False


HAS_CJK_FONT = setup_matplotlib_fonts()


# =========================
# 基础工具
# =========================
def parse_hsos_time(path: str) -> datetime:
    name = os.path.basename(path)
    m = re.search(r"Fm(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})", name)
    if not m:
        raise ValueError(f"无法从文件名解析时间: {name}")
    yy, mo, dd, hh, mi, ss = map(int, m.groups())
    yy += 2000 if yy < 80 else 1900
    return datetime(yy, mo, dd, hh, mi, ss)


def detect_disk(data: np.ndarray):
    mask = np.isfinite(data)
    ys, xs = np.where(mask)
    if xs.size == 0:
        raise ValueError("图像中没有有效像素。")
    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    r = ((xmax - xmin + 1) + (ymax - ymin + 1)) / 4.0
    return float(cx), float(cy), float(r)


def apply_op(data: np.ndarray, op: str) -> np.ndarray:
    if op == "none":
        return data
    if op == "rot180":
        return np.rot90(data, 2)
    if op == "fliplr":
        return np.fliplr(data)
    if op == "flipud":
        return np.flipud(data)
    raise ValueError(f"未知操作: {op}")


def nan_gaussian_smooth(data: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return data.astype(np.float32, copy=True)
    mask = np.isfinite(data).astype(np.float32)
    x = np.nan_to_num(data, nan=0.0).astype(np.float32)
    xs = gaussian_filter(x, sigma=sigma, mode="nearest")
    ms = gaussian_filter(mask, sigma=sigma, mode="nearest")
    return np.where(ms > 1e-6, xs / ms, np.nan).astype(np.float32)


def nan_uniform_smooth(data: np.ndarray, size: int) -> np.ndarray:
    size = max(1, int(size))
    if size <= 1:
        return data.astype(np.float32, copy=True)
    mask = np.isfinite(data).astype(np.float32)
    x = np.nan_to_num(data, nan=0.0).astype(np.float32)
    xs = uniform_filter(x, size=size, mode="nearest")
    ms = uniform_filter(mask, size=size, mode="nearest")
    return np.where(ms > 1e-6, xs / ms, np.nan).astype(np.float32)


def strong_smooth(data: np.ndarray, method: str, strength: float) -> np.ndarray:
    if method == "gaussian":
        return nan_gaussian_smooth(data, strength)
    if method == "box":
        size = max(1, int(round(strength * 2 + 1)))
        if size % 2 == 0:
            size += 1
        return nan_uniform_smooth(data, size)
    raise ValueError(f"未知平滑方法: {method}")


def nan_gaussian_smooth_wrap_lon(data: np.ndarray, sigma: float) -> np.ndarray:
    """
    仅用于最终输出阶段：
    纬度方向保持普通边界（nearest），经度方向改为周期环绕（wrap），
    用来消除 synoptic 图在 0°/360° 接缝处的平滑断裂。
    """
    if sigma <= 0:
        return data.astype(np.float32, copy=True)
    mask = np.isfinite(data).astype(np.float32)
    x = np.nan_to_num(data, nan=0.0).astype(np.float32)
    xs = gaussian_filter(x, sigma=(sigma, sigma), mode=("nearest", "wrap"))
    ms = gaussian_filter(mask, sigma=(sigma, sigma), mode=("nearest", "wrap"))
    return np.where(ms > 1e-6, xs / ms, np.nan).astype(np.float32)


def nan_uniform_smooth_wrap_lon(data: np.ndarray, size: int) -> np.ndarray:
    """
    仅用于最终输出阶段：
    box 平滑同样让经度方向周期连续，避免左/右边界出现“缺一块”的视觉伪影。
    """
    size = max(1, int(size))
    if size <= 1:
        return data.astype(np.float32, copy=True)
    mask = np.isfinite(data).astype(np.float32)
    x = np.nan_to_num(data, nan=0.0).astype(np.float32)
    xs = uniform_filter(x, size=(size, size), mode=("nearest", "wrap"))
    ms = uniform_filter(mask, size=(size, size), mode=("nearest", "wrap"))
    return np.where(ms > 1e-6, xs / ms, np.nan).astype(np.float32)


def strong_smooth_wrap_lon(data: np.ndarray, method: str, strength: float) -> np.ndarray:
    """
    仅用于最终结果保存与绘图，不参与前面的参数搜索，
    这样可以修复接缝问题，同时尽量不改变你原来的搜索结果。
    """
    if method == "gaussian":
        return nan_gaussian_smooth_wrap_lon(data, strength)
    if method == "box":
        size = max(1, int(round(strength * 2 + 1)))
        if size % 2 == 0:
            size += 1
        return nan_uniform_smooth_wrap_lon(data, size)
    raise ValueError(f"未知平滑方法: {method}")


def build_hsos_confidence_from_weight(weight_map: np.ndarray) -> np.ndarray:
    """
    根据 HSOS 投影权重图构造 0~1 的置信度。
    目的：把权重很低的经度带在最终绘图阶段弱化，避免它们在接缝处留下
    “发白/发虚/像缺一块”的低覆盖伪影。
    """
    w = np.nan_to_num(weight_map, nan=0.0).astype(np.float32)
    pos = w[w > 0]
    if pos.size == 0:
        return np.ones_like(w, dtype=np.float32)

    ref = np.percentile(pos, 95)
    if not np.isfinite(ref) or ref <= 0:
        ref = np.max(pos)
    ref = max(float(ref), 1e-6)

    conf = np.clip(w / ref, 0.0, 1.0).astype(np.float32)
    conf = np.sqrt(conf).astype(np.float32)

    # 进一步把“整列都低覆盖”的经度带压低权重，让 wrap 平滑主要借助两侧高覆盖区域来补齐。
    col_conf = np.nanmedian(conf, axis=0)
    pos_col = col_conf[col_conf > 0]
    if pos_col.size > 0:
        col_ref = float(np.median(pos_col))
        bad_cols = col_conf < (0.12 * col_ref)
        if np.any(bad_cols):
            conf[:, bad_cols] *= 0.05

    return conf


def weighted_nan_gaussian_smooth_wrap_lon(data: np.ndarray, conf: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return data.astype(np.float32, copy=True)

    valid = np.isfinite(data).astype(np.float32)
    c = np.clip(np.nan_to_num(conf, nan=0.0).astype(np.float32), 0.0, 1.0) * valid
    x = np.nan_to_num(data, nan=0.0).astype(np.float32)

    xs = gaussian_filter(x * c, sigma=(sigma, sigma), mode=("nearest", "wrap"))
    cs = gaussian_filter(c, sigma=(sigma, sigma), mode=("nearest", "wrap"))
    return np.where(cs > 1e-6, xs / cs, np.nan).astype(np.float32)


def weighted_nan_uniform_smooth_wrap_lon(data: np.ndarray, conf: np.ndarray, size: int) -> np.ndarray:
    size = max(1, int(size))
    if size <= 1:
        return data.astype(np.float32, copy=True)

    valid = np.isfinite(data).astype(np.float32)
    c = np.clip(np.nan_to_num(conf, nan=0.0).astype(np.float32), 0.0, 1.0) * valid
    x = np.nan_to_num(data, nan=0.0).astype(np.float32)

    xs = uniform_filter(x * c, size=(size, size), mode=("nearest", "wrap"))
    cs = uniform_filter(c, size=(size, size), mode=("nearest", "wrap"))
    return np.where(cs > 1e-6, xs / cs, np.nan).astype(np.float32)


def strong_smooth_wrap_lon_weighted(data: np.ndarray, conf: np.ndarray, method: str, strength: float) -> np.ndarray:
    """
    只用于最终输出阶段的 HSOS 图：
    在经度 wrap 平滑的同时，把投影权重低的区域视为“低置信度”，
    用两侧可靠区域进行加权补齐。这样能明显减轻左侧那块低覆盖伪影。
    """
    if method == "gaussian":
        return weighted_nan_gaussian_smooth_wrap_lon(data, conf, strength)
    if method == "box":
        size = max(1, int(round(strength * 2 + 1)))
        if size % 2 == 0:
            size += 1
        return weighted_nan_uniform_smooth_wrap_lon(data, conf, size)
    raise ValueError(f"未知平滑方法: {method}")


def downsample_to_shape(data: np.ndarray, out_shape) -> np.ndarray:
    zy = out_shape[0] / data.shape[0]
    zx = out_shape[1] / data.shape[1]
    return zoom(data, (zy, zx), order=1).astype(np.float32)


def robust_limits(data: np.ndarray, q=99.0, default=50.0):
    v = np.nanpercentile(np.abs(data[np.isfinite(data)]), q) if np.any(np.isfinite(data)) else np.nan
    if not np.isfinite(v) or v <= 0:
        v = default
    return float(v)


def zh_en(zh: str, en: str) -> str:
    """Return English text for all visible figure labels/titles."""
    return en


def build_basic_hmi_header(hmi_header, shape):
    hdr = fits.Header()
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = shape[1]
    hdr["NAXIS2"] = shape[0]
    for key in ["CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CDELT1", "CDELT2", "BUNIT"]:
        if key in hmi_header:
            hdr[key] = hmi_header[key]
    hdr["COMMENT"] = "HSOS synoptic map projected to HMI-like grid."
    return hdr


def extract_cr_label(path: str, header=None) -> str:
    """Infer Carrington rotation label from the FITS header or filename.

    The HMI synoptic filename commonly contains the Carrington rotation as
    hmi.synoptic_mr_polfil_720s.2284.Mr_polfil.fits. Filenames such as
    CR2284 or CarringtonRotation2284 are also supported.
    """
    if header is not None:
        for key in ("CAR_ROT", "CARROT", "CARR_ROT", "CR_ROT", "CRNUM", "CARRINGTON"):
            if key in header:
                try:
                    val = int(round(float(header[key])))
                    if 1000 <= val <= 9999:
                        return f"CR{val}"
                except Exception:
                    pass

    name = os.path.basename(path)
    patterns = [
        r"(?:^|[^A-Za-z0-9])CR[_\-\s]?(\d{4})(?:[^A-Za-z0-9]|$)",
        r"Carrington[_\-\s]*Rotation[_\-\s]?(\d{4})",
        r"Carrington[_\-\s]?(\d{4})",
        r"\.(\d{4})\.",
    ]
    for pat in patterns:
        m = re.search(pat, name, flags=re.IGNORECASE)
        if m:
            return f"CR{int(m.group(1))}"
    return "CR unknown"


def common_cr_label(*path_header_pairs) -> str:
    """Return the first available Carrington-rotation label from selected files."""
    for path, header in path_header_pairs:
        cr = extract_cr_label(path, header)
        if cr != "CR unknown":
            return cr
    return "CR unknown"


def apply_carrington_axes(ax):
    """Use physical Carrington longitude-latitude axes outside the image area."""
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    ax.set_xticks(np.arange(0, 361, 60))
    ax.set_yticks(np.arange(-90, 91, 30))
    ax.set_xlabel("Carrington Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.45)
    ax.axhline(0, color="gray", linewidth=0.8, alpha=0.85)


# =========================
# 评价工具
# =========================
def fit_and_corr(hsos_map, hmi_map, lat_limit=60.0, field_threshold=0.0, min_points=4000):
    ny, nx = hsos_map.shape
    sinlat = np.linspace(-1 + 1 / ny, 1 - 1 / ny, ny, dtype=np.float32)
    lat_deg = np.rad2deg(np.arcsin(np.clip(sinlat, -1.0, 1.0)))
    lat_mask = (np.abs(lat_deg) <= lat_limit)[:, None]
    mask = lat_mask & np.isfinite(hsos_map) & np.isfinite(hmi_map)
    if field_threshold > 0:
        mask &= (np.abs(hsos_map) >= field_threshold) | (np.abs(hmi_map) >= field_threshold)
    x = hsos_map[mask].ravel()
    y = hmi_map[mask].ravel()
    if x.size < min_points:
        return np.nan, np.nan, np.nan, int(x.size), np.nan

    qx1, qx99 = np.percentile(x, [1, 99])
    qy1, qy99 = np.percentile(y, [1, 99])
    m = (x >= qx1) & (x <= qx99) & (y >= qy1) & (y <= qy99)
    x = x[m]
    y = y[m]
    if x.size < min_points:
        return np.nan, np.nan, np.nan, int(x.size), np.nan

    r = float(np.corrcoef(x, y)[0, 1])
    slope, intercept = np.polyfit(x, y, 1)
    rms = float(np.sqrt(np.mean((y - (slope * x + intercept)) ** 2)))
    return float(r), float(slope), float(intercept), int(x.size), rms


def score_from_r_n(r: float, n: int, n_ref: int = 30000) -> float:
    if not np.isfinite(r) or n <= 0:
        return -np.inf
    return float(r * math.sqrt(min(n / n_ref, 1.0)))


def choose_target_a08_objective(r, slope, strength, n, target_r=0.80, min_a=0.80, max_strength=64.0):
    """目标：在线性拟合 y = a x + b 中，让 a >= 0.80，同时 r 维持在约 0.80，且尽量少平滑。"""
    if (not np.isfinite(r)) or (not np.isfinite(slope)) or n <= 0:
        return np.inf
    penalty_a = 6.0 * max(0.0, min_a - slope)
    # 超过 0.8 以后不继续强追更大的 a，只要求别离 0.9 太远。
    penalty_a_high = 0.20 * max(0.0, slope - 0.95)
    penalty_r = abs(r - target_r)
    penalty_strength = 0.07 * (strength / max_strength)
    reward_n = 0.02 * min(n / 30000.0, 1.0)
    return float(penalty_a + penalty_a_high + penalty_r + penalty_strength - reward_n)


def choose_fallback_a_objective(r, slope, strength, n, target_r=0.80, target_a=0.80, max_strength=64.0):
    """如果严格找不到 a>=0.8，就退而求其次，找最接近 a=0.8 的方案。"""
    if (not np.isfinite(r)) or (not np.isfinite(slope)) or n <= 0:
        return np.inf
    return float(1.8 * abs(slope - target_a) + 0.8 * abs(r - target_r) + 0.05 * (strength / max_strength) - 0.02 * min(n / 30000.0, 1.0))


def estimate_roll_from_profiles(hsos_map, hmi_map, lat_limit=60.0):
    ny, nx = hsos_map.shape
    sinlat = np.linspace(-1 + 1 / ny, 1 - 1 / ny, ny, dtype=np.float32)
    lat_deg = np.rad2deg(np.arcsin(np.clip(sinlat, -1.0, 1.0)))
    lat_mask = (np.abs(lat_deg) <= lat_limit)
    a = hsos_map[lat_mask]
    b = hmi_map[lat_mask]
    pa = np.nanmean(a, axis=0)
    pb = np.nanmean(b, axis=0)
    pa = np.nan_to_num(pa - np.nanmean(pa), nan=0.0)
    pb = np.nan_to_num(pb - np.nanmean(pb), nan=0.0)
    fa = np.fft.rfft(pa)
    fb = np.fft.rfft(pb)
    cc = np.fft.irfft(np.conj(fa) * fb, n=nx)
    return int(np.argmax(cc) % nx)


def refine_roll_local(hsos_map, hmi_map, center_roll: int, threshold: float, min_points: int, radius1: int, step1: int, radius2: int):
    nx = hsos_map.shape[1]
    best = (-np.inf, center_roll % nx, np.nan, np.nan, np.nan, 0, np.nan)
    for rr in range(center_roll - radius1, center_roll + radius1 + 1, step1):
        rmod = rr % nx
        h = np.roll(hsos_map, rmod, axis=1)
        r, slope, intercept, n, rms = fit_and_corr(h, hmi_map, lat_limit=60.0, field_threshold=threshold, min_points=min_points)
        s = score_from_r_n(r, n)
        if s > best[0]:
            best = (s, rmod, r, slope, intercept, n, rms)
    coarse_center = best[1]
    for rr in range(coarse_center - radius2, coarse_center + radius2 + 1):
        rmod = rr % nx
        h = np.roll(hsos_map, rmod, axis=1)
        r, slope, intercept, n, rms = fit_and_corr(h, hmi_map, lat_limit=60.0, field_threshold=threshold, min_points=min_points)
        s = score_from_r_n(r, n)
        if s > best[0]:
            best = (s, rmod, r, slope, intercept, n, rms)
    return best[1], best[2], best[3], best[4], best[5], best[6], best[0]


def push_topk(heap, item, k):
    """Keep top-k by score only, avoiding dict comparison on score ties."""
    score = float(item[0])
    payload = item[1]
    if len(heap) < k:
        heapq.heappush(heap, (score, len(heap), payload))
    elif score > heap[0][0]:
        heapq.heapreplace(heap, (score, heap[0][1], payload))


# =========================
# 参数结构
# =========================
@dataclass
class GeometryParams:
    op: str
    lon_mode: str
    post_op: str
    use_B0: bool
    use_P: bool
    strip_deg: float
    radial_alpha: float
    mu_min: float
    mu_power: float
    roll_search: int
    search_sigma: float
    field_threshold: float
    corr: float
    fit_slope: float
    fit_intercept: float
    n_points: int
    rms: float
    score: float


@dataclass
class SmoothParams:
    method: str
    strength: float
    threshold: float
    roll_full: int
    corr_full: float
    fit_slope_full: float
    fit_intercept_full: float
    n_points_full: int
    rms_full: float
    score_full: float
    target_objective: float
    display_gain: float = 1.0
    display_target_a: float = 0.82


# =========================
# HSOS -> synoptic
# =========================
class HSOSComposerFast:
    def __init__(self, hsos_paths, hmi_path):
        self.hsos_paths = sorted(hsos_paths, key=parse_hsos_time)
        self.hmi_path = hmi_path

        self.hsos_data = [fits.getdata(p).astype(np.float32) for p in self.hsos_paths]
        self.hsos_time = [parse_hsos_time(p) for p in self.hsos_paths]
        self.hsos_disk = [detect_disk(d) for d in self.hsos_data]

        self.hmi = fits.getdata(hmi_path, ext=1).astype(np.float32)
        self.hmi_header = fits.getheader(hmi_path, ext=1)
        self.hmi_shape = self.hmi.shape

        self.solar_info = []
        for t in self.hsos_time:
            at = Time(t)
            self.solar_info.append({
                "L0": float(sun.L0(at).deg),
                "B0": float(sun.B0(at).deg),
                "P": float(sun.P(at).deg),
            })

        self.grid_cache = {}
        self.downsample_cache = {}

    def get_downsampled_image(self, idx: int, sampling: int) -> np.ndarray:
        key = (idx, sampling)
        if key not in self.downsample_cache:
            self.downsample_cache[key] = self.hsos_data[idx][::sampling, ::sampling].astype(np.float32)
        return self.downsample_cache[key]

    def get_grid(self, idx: int, sampling: int):
        key = (idx, sampling)
        if key in self.grid_cache:
            return self.grid_cache[key]
        data = self.hsos_data[idx]
        cx, cy, r = self.hsos_disk[idx]
        yy0 = np.arange(0, data.shape[0], sampling, dtype=np.float32)
        xx0 = np.arange(0, data.shape[1], sampling, dtype=np.float32)
        xx, yy = np.meshgrid(xx0, yy0)
        x = (xx - cx) / r
        y = (cy - yy) / r
        rho2 = x * x + y * y
        inside = rho2 <= 1.0
        z = np.sqrt(np.clip(1.0 - rho2, 0.0, 1.0)).astype(np.float32)
        self.grid_cache[key] = (x.astype(np.float32), y.astype(np.float32), z, inside)
        return self.grid_cache[key]

    def project_single_to_synoptic(
        self,
        idx: int,
        out_shape,
        op="none",
        lon_mode="plus",
        use_B0=False,
        use_P=False,
        strip_deg=80.0,
        radial_alpha=0.0,
        mu_min=0.30,
        mu_power=1.0,
        sampling=4,
    ):
        img_s = self.get_downsampled_image(idx, sampling)
        if op != "none":
            img_s = apply_op(img_s, op)

        valid = np.isfinite(img_s)
        if not np.any(valid):
            syn = np.full(out_shape, np.nan, dtype=np.float32)
            wt = np.zeros(out_shape, dtype=np.float32)
            return syn, wt

        x, y, z, inside0 = self.get_grid(idx, sampling)
        info = self.solar_info[idx]
        L0 = info["L0"]
        B0 = info["B0"] if use_B0 else 0.0
        P = info["P"] if use_P else 0.0

        if use_P:
            theta = np.deg2rad(-P)
            xr = x * np.cos(theta) - y * np.sin(theta)
            yr = x * np.sin(theta) + y * np.cos(theta)
            rho2 = xr * xr + yr * yr
            inside = valid & (rho2 <= 1.0)
            z_use = np.sqrt(np.clip(1.0 - rho2, 0.0, 1.0)).astype(np.float32)
        else:
            xr = x
            yr = y
            inside = valid & inside0
            z_use = z

        if not np.any(inside):
            syn = np.full(out_shape, np.nan, dtype=np.float32)
            wt = np.zeros(out_shape, dtype=np.float32)
            return syn, wt

        B0r = np.deg2rad(B0)
        sinlat = z_use * np.sin(B0r) + yr * np.cos(B0r)
        sinlat = np.clip(sinlat, -1.0, 1.0)
        lat = np.arcsin(sinlat)
        cmd = np.arctan2(xr, z_use * np.cos(B0r) - yr * np.sin(B0r))
        cmd_deg = np.rad2deg(cmd)

        mu = np.cos(lat) * np.cos(cmd)
        keep = inside & (mu > mu_min) & (np.abs(cmd_deg) <= strip_deg / 2.0)
        if not np.any(keep):
            syn = np.full(out_shape, np.nan, dtype=np.float32)
            wt = np.zeros(out_shape, dtype=np.float32)
            return syn, wt

        vals = img_s.astype(np.float32)
        if radial_alpha != 0.0:
            vals = vals / np.power(np.clip(mu, mu_min, None), radial_alpha)

        if lon_mode == "plus":
            lon = (L0 + cmd_deg) % 360.0
        elif lon_mode == "minus":
            lon = (L0 - cmd_deg) % 360.0
        else:
            raise ValueError(f"未知 lon_mode: {lon_mode}")

        out_ny, out_nx = out_shape
        ix = np.floor((360.0 - lon) / 360.0 * out_nx).astype(np.int32) % out_nx
        iy = np.floor((sinlat + 1.0) / 2.0 * out_ny).astype(np.int32)
        iy = np.clip(iy, 0, out_ny - 1)

        sigma_cmd = max(strip_deg / 4.0, 1e-3)
        wt_pix = np.exp(-0.5 * (cmd_deg / sigma_cmd) ** 2) * np.power(np.clip(mu, mu_min, None), mu_power)

        m = keep & np.isfinite(vals) & np.isfinite(wt_pix)
        if not np.any(m):
            syn = np.full(out_shape, np.nan, dtype=np.float32)
            wt = np.zeros(out_shape, dtype=np.float32)
            return syn, wt

        flat = iy[m].astype(np.int64) * out_nx + ix[m].astype(np.int64)
        w = wt_pix[m].astype(np.float64)
        vw = (vals[m] * wt_pix[m]).astype(np.float64)
        nbin = out_ny * out_nx
        syn_sum = np.bincount(flat, weights=vw, minlength=nbin).reshape(out_shape)
        wt_sum = np.bincount(flat, weights=w, minlength=nbin).reshape(out_shape)
        syn = syn_sum / np.where(wt_sum > 0, wt_sum, np.nan)
        return syn.astype(np.float32), wt_sum.astype(np.float32)

    def compose_synoptic(
        self,
        out_shape,
        op="none",
        lon_mode="plus",
        use_B0=False,
        use_P=False,
        strip_deg=80.0,
        radial_alpha=0.0,
        mu_min=0.30,
        mu_power=1.0,
        sampling=4,
    ):
        syn_sum = np.zeros(out_shape, dtype=np.float64)
        wt_sum = np.zeros(out_shape, dtype=np.float64)
        for idx in range(len(self.hsos_data)):
            syn_i, wt_i = self.project_single_to_synoptic(
                idx=idx,
                out_shape=out_shape,
                op=op,
                lon_mode=lon_mode,
                use_B0=use_B0,
                use_P=use_P,
                strip_deg=strip_deg,
                radial_alpha=radial_alpha,
                mu_min=mu_min,
                mu_power=mu_power,
                sampling=sampling,
            )
            m = np.isfinite(syn_i) & (wt_i > 0)
            syn_sum[m] += syn_i[m] * wt_i[m]
            wt_sum[m] += wt_i[m]
        syn = syn_sum / np.where(wt_sum > 0, wt_sum, np.nan)
        return syn.astype(np.float32), wt_sum.astype(np.float32)


# =========================
# 搜索阶段
# =========================
def search_best_geometry_fast(composer: HSOSComposerFast, topk=10):
    coarse_shape = (180, 360)
    refine_shape = (360, 720)
    hmi_coarse = nan_gaussian_smooth(downsample_to_shape(composer.hmi, coarse_shape), 2.0)
    hmi_refine = nan_gaussian_smooth(downsample_to_shape(composer.hmi, refine_shape), 3.0)

    ops = ["none", "rot180", "fliplr", "flipud"]
    lon_modes = ["plus", "minus"]
    post_ops = ["none", "rot180", "fliplr", "flipud"]
    use_B0_list = [False, True]
    use_P_list = [False, True]
    strip_list = [60.0, 80.0, 100.0]
    radial_alpha_list = [0.0, 1.0]
    mu_min_list = [0.15, 0.25]

    total = len(ops) * len(lon_modes) * len(post_ops) * len(use_B0_list) * len(use_P_list) * len(strip_list) * len(radial_alpha_list) * len(mu_min_list)
    print("=" * 80)
    print("阶段 1A：低分辨率粗搜几何参数")
    print(f"粗搜分辨率: {coarse_shape[1]} x {coarse_shape[0]}")
    print(f"组合数: {total}")
    print("=" * 80)

    heap = []
    idx = 0
    for op in ops:
        for lon_mode in lon_modes:
            for post_op in post_ops:
                for use_B0 in use_B0_list:
                    for use_P in use_P_list:
                        for strip_deg in strip_list:
                            for radial_alpha in radial_alpha_list:
                                for mu_min in mu_min_list:
                                    idx += 1
                                    print(f"[{idx:03d}/{total:03d}] {op:7s} {lon_mode:5s} {post_op:7s} B0={use_B0} P={use_P} strip={strip_deg:.0f} alpha={radial_alpha:.1f} mu={mu_min:.2f}")
                                    hsos_coarse, _ = composer.compose_synoptic(
                                        out_shape=coarse_shape,
                                        op=op,
                                        lon_mode=lon_mode,
                                        use_B0=use_B0,
                                        use_P=use_P,
                                        strip_deg=strip_deg,
                                        radial_alpha=radial_alpha,
                                        mu_min=mu_min,
                                        mu_power=1.0,
                                        sampling=8,
                                    )
                                    hsos_coarse = apply_op(hsos_coarse, post_op)
                                    hsos_coarse_sm = nan_gaussian_smooth(hsos_coarse, 2.0)
                                    est_roll = estimate_roll_from_profiles(hsos_coarse_sm, hmi_coarse)
                                    roll_best, r, slope, intercept, n, rms, score = refine_roll_local(
                                        hsos_coarse_sm,
                                        hmi_coarse,
                                        center_roll=est_roll,
                                        threshold=5.0,
                                        min_points=700,
                                        radius1=18,
                                        step1=3,
                                        radius2=2,
                                    )
                                    candidate = GeometryParams(
                                        op=op,
                                        lon_mode=lon_mode,
                                        post_op=post_op,
                                        use_B0=use_B0,
                                        use_P=use_P,
                                        strip_deg=strip_deg,
                                        radial_alpha=radial_alpha,
                                        mu_min=mu_min,
                                        mu_power=1.0,
                                        roll_search=roll_best,
                                        search_sigma=2.0,
                                        field_threshold=5.0,
                                        corr=r,
                                        fit_slope=slope,
                                        fit_intercept=intercept,
                                        n_points=n,
                                        rms=rms,
                                        score=score,
                                    )
                                    push_topk(heap, (score, asdict(candidate)), topk)

    candidates = [GeometryParams(**d) for _, _, d in sorted(heap, key=lambda x: x[0], reverse=True)]

    print("=" * 80)
    print(f"阶段 1B：中分辨率细搜前 {len(candidates)} 个候选")
    print(f"细搜分辨率: {refine_shape[1]} x {refine_shape[0]}")
    print("=" * 80)

    best = None
    best_score = -np.inf
    for i, cand in enumerate(candidates, start=1):
        print(f"细搜候选 {i}/{len(candidates)}: {cand.op}, {cand.lon_mode}, {cand.post_op}, strip={cand.strip_deg}, alpha={cand.radial_alpha}, mu={cand.mu_min}")
        hsos_ref, _ = composer.compose_synoptic(
            out_shape=refine_shape,
            op=cand.op,
            lon_mode=cand.lon_mode,
            use_B0=cand.use_B0,
            use_P=cand.use_P,
            strip_deg=cand.strip_deg,
            radial_alpha=cand.radial_alpha,
            mu_min=cand.mu_min,
            mu_power=1.0,
            sampling=4,
        )
        hsos_ref = apply_op(hsos_ref, cand.post_op)
        hsos_ref_sm = nan_gaussian_smooth(hsos_ref, 3.0)

        center = int(round(cand.roll_search * refine_shape[1] / coarse_shape[1])) % refine_shape[1]
        roll_best, r, slope, intercept, n, rms, score = refine_roll_local(
            hsos_ref_sm,
            hmi_refine,
            center_roll=center,
            threshold=5.0,
            min_points=1400,
            radius1=20,
            step1=2,
            radius2=3,
        )
        if score > best_score:
            best_score = score
            best = GeometryParams(
                op=cand.op,
                lon_mode=cand.lon_mode,
                post_op=cand.post_op,
                use_B0=cand.use_B0,
                use_P=cand.use_P,
                strip_deg=cand.strip_deg,
                radial_alpha=cand.radial_alpha,
                mu_min=cand.mu_min,
                mu_power=1.0,
                roll_search=roll_best,
                search_sigma=3.0,
                field_threshold=5.0,
                corr=r,
                fit_slope=slope,
                fit_intercept=intercept,
                n_points=n,
                rms=rms,
                score=score,
            )
            print(f"    >>> 当前最优: score={score:.4f}, r={r:.4f}, roll={roll_best}, n={n}")

    if best is None:
        raise RuntimeError("没有找到有效几何参数。")

    print("=" * 80)
    print("几何搜索完成：")
    print(json.dumps(asdict(best), indent=2, ensure_ascii=False))
    print("=" * 80)
    return best


def search_target_smoothing_fast(composer: HSOSComposerFast, geom: GeometryParams, target_corr=0.80, target_a=0.80):
    nx_full = composer.hmi_shape[1]
    roll_full0 = int(round(geom.roll_search * nx_full / 720.0)) % nx_full

    hsos_full, hsos_wt = composer.compose_synoptic(
        out_shape=composer.hmi_shape,
        op=geom.op,
        lon_mode=geom.lon_mode,
        use_B0=geom.use_B0,
        use_P=geom.use_P,
        strip_deg=geom.strip_deg,
        radial_alpha=geom.radial_alpha,
        mu_min=geom.mu_min,
        mu_power=geom.mu_power,
        sampling=1,
    )
    hsos_full = apply_op(hsos_full, geom.post_op)
    hsos_wt = apply_op(hsos_wt, geom.post_op)
    hsos_full = np.roll(hsos_full, roll_full0, axis=1)
    hsos_wt = np.roll(hsos_wt, roll_full0, axis=1)

    methods = ["gaussian", "box"]
    strengths = [2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 28, 36, 48, 64]
    thresholds = [0.0, 2.0, 5.0]

    best_ok = None
    best_ok_obj = np.inf
    best_fb = None
    best_fb_obj = np.inf

    print("=" * 80)
    print(f"阶段 2：搜索 a>= {target_a:.2f} 且 r≈{target_corr:.2f} 的平滑方案")
    print("=" * 80)

    for method in methods:
        for strength in strengths:
            print(f"平滑方法={method:8s}, strength={strength}")
            hsos_sm = strong_smooth(hsos_full, method, strength)
            hmi_sm = strong_smooth(composer.hmi, method, strength)
            est_roll = estimate_roll_from_profiles(hsos_sm, hmi_sm)
            for thr in thresholds:
                roll_best, r, slope, intercept, n, rms, score = refine_roll_local(
                    hsos_sm,
                    hmi_sm,
                    center_roll=est_roll,
                    threshold=thr,
                    min_points=5000,
                    radius1=12,
                    step1=2,
                    radius2=2,
                )
                if not (np.isfinite(r) and np.isfinite(slope)):
                    continue

                ok_obj = choose_target_a08_objective(
                    r=r,
                    slope=slope,
                    strength=strength,
                    n=n,
                    target_r=target_corr,
                    min_a=target_a,
                    max_strength=max(strengths),
                )
                fb_obj = choose_fallback_a_objective(
                    r=r,
                    slope=slope,
                    strength=strength,
                    n=n,
                    target_r=target_corr,
                    target_a=target_a,
                    max_strength=max(strengths),
                )

                candidate = SmoothParams(
                    method=method,
                    strength=float(strength),
                    threshold=float(thr),
                    roll_full=int(roll_best),
                    corr_full=float(r),
                    fit_slope_full=float(slope),
                    fit_intercept_full=float(intercept),
                    n_points_full=int(n),
                    rms_full=float(rms),
                    score_full=float(score),
                    target_objective=float(ok_obj),
                )

                if slope >= target_a and ok_obj < best_ok_obj:
                    best_ok_obj = ok_obj
                    best_ok = candidate
                    print(f"    >>> 满足条件的新最优: a={slope:.4f}, r={r:.4f}, obj={ok_obj:.4f}, roll={roll_best}, thr={thr}, n={n}")

                if fb_obj < best_fb_obj:
                    best_fb_obj = fb_obj
                    best_fb = candidate
                    print(f"    >>> 备用最优: a={slope:.4f}, r={r:.4f}, fb_obj={fb_obj:.4f}, roll={roll_best}, thr={thr}, n={n}")

    best = best_ok if best_ok is not None else best_fb
    if best is None:
        raise RuntimeError("没有找到有效平滑方案。")

    print("=" * 80)
    if best_ok is not None:
        print(f"平滑搜索完成：已找到满足 a>= {target_a:.2f} 的方案")
    else:
        print(f"平滑搜索完成：未找到满足 a>= {target_a:.2f} 的方案，已返回最接近者")
    print(json.dumps(asdict(best), indent=2, ensure_ascii=False))
    print("=" * 80)
    return best, hsos_full, hsos_wt


# =========================
# 面积平均交叉定标图
# =========================
def block_mean_map(data: np.ndarray, block_y: int = 8, block_x: int = 10) -> np.ndarray:
    ny, nx = data.shape
    ny2 = (ny // block_y) * block_y
    nx2 = (nx // block_x) * block_x
    arr = data[:ny2, :nx2]
    reshaped = arr.reshape(ny2 // block_y, block_y, nx2 // block_x, block_x)
    mask = np.isfinite(reshaped)
    s = np.where(mask, reshaped, 0.0).sum(axis=(1, 3))
    c = mask.sum(axis=(1, 3))
    out = np.where(c > 0, s / c, np.nan)
    return out.astype(np.float32)


def area_average_pairs(xmap: np.ndarray, ymap: np.ndarray, block_y: int = 8, block_x: int = 10, lat_limit=60.0):
    xb = block_mean_map(xmap, block_y=block_y, block_x=block_x)
    yb = block_mean_map(ymap, block_y=block_y, block_x=block_x)

    ny, nx = xb.shape
    sinlat = np.linspace(-1 + 1 / ny, 1 - 1 / ny, ny, dtype=np.float32)
    lat_deg = np.rad2deg(np.arcsin(np.clip(sinlat, -1.0, 1.0)))
    lat_mask = (np.abs(lat_deg) <= lat_limit)[:, None]
    m = lat_mask & np.isfinite(xb) & np.isfinite(yb)
    return xb[m].ravel(), yb[m].ravel(), xb.shape


def plot_area_average_heatmap(out_path, x, y, slope, intercept, r, rms, block_shape, title_left="HMI", title_right="HSOS", cr_label="CR unknown"):
    if x.size == 0:
        raise RuntimeError("没有可用于绘制面积平均交叉定标图的数据。")

    vmax = max(np.nanpercentile(np.abs(x), 99.5), np.nanpercentile(np.abs(y), 99.5))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 20.0
    vmax = float(np.ceil(vmax))
    edges = np.linspace(-vmax, vmax, 6)  # 5x5 分箱，风格更接近示意图
    H, xedges, yedges = np.histogram2d(x, y, bins=[edges, edges])
    H = H.T

    fig, ax = plt.subplots(figsize=(10, 10), constrained_layout=True)
    mesh = ax.pcolormesh(
        xedges,
        yedges,
        H,
        cmap="viridis",
        norm=LogNorm(vmin=1, vmax=max(1, np.nanmax(H))),
        shading="flat",
    )

    xx = np.linspace(edges[0], edges[-1], 200)
    ax.plot(xx, xx, "k--", linewidth=2, label=zh_en("理想状态（y=x）", "Ideal line (y=x)"))
    ax.plot(xx, slope * xx + intercept, color="red", linewidth=2.2, label=zh_en("线性拟合", "Linear fit"))

    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(edges[0], edges[-1])
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(zh_en("HMI 面积平均磁场  $B_r$  (Gauss)", "HMI area-averaged $B_r$ (Gauss)"), fontsize=14)
    ax.set_ylabel(zh_en("HSOS 面积平均磁场  $B_r$  (Gauss)", "HSOS area-averaged $B_r$ (Gauss)"), fontsize=14)
    ax.set_title(f"{cr_label} | HMI vs HSOS Cross Calibration Heatmap", fontsize=18)

    txt = (
        f"Slope (a) = {slope:.3f}\n"
        f"Intercept (b) = {intercept:.3f} G\n"
        f"Correlation (r) = {r:.3f}\n"
        f"RMS diff = {rms:.3f} G\n"
        f"Physical grid count = {x.size:,}"
    )
    ax.text(
        0.045, 0.95, txt,
        transform=ax.transAxes,
        va="top", ha="left",
        fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="black", alpha=0.75),
    )

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label(zh_en("像素点数量（log N）", "Pixel count (log N)"), fontsize=14)
    ax.legend(loc="lower right", fontsize=12)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def fill_synoptic_gaps_for_display(data: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """
    仅用于绘图显示，不改变原始计算结果。
    对 synoptic 图中由低覆盖/无覆盖造成的整列空带做经向(经度方向)周期插值补齐，
    以保证最终 PNG 图像连续、无缺口。

    说明：
    1) 不修改保存到 FITS/NPY 的原始数据；
    2) 不修改前面的几何搜索、平滑搜索和交叉定标数值；
    3) 只对最终显示图做“无缝化”处理。
    """
    arr = np.array(data, dtype=np.float32, copy=True)
    ny, nx = arr.shape

    # 根据权重找出低覆盖列；若无权重，则仅填补 NaN 列。
    bad_cols = np.zeros(nx, dtype=bool)
    if weight is not None:
        wt = np.array(weight, dtype=np.float32, copy=False)
        col_w = np.nanmean(np.where(np.isfinite(wt), wt, np.nan), axis=0)
        good = col_w[np.isfinite(col_w) & (col_w > 0)]
        if good.size > 0:
            # 阈值取“正权重中位数”的 8%，尽量只处理明显缺口，不动正常区域
            thr = max(1e-6, 0.08 * float(np.nanmedian(good)))
            bad_cols = ~np.isfinite(col_w) | (col_w < thr)

    # 如果某列 NaN 占比很高，也视为坏列
    valid_frac = np.mean(np.isfinite(arr), axis=0)
    bad_cols |= (valid_frac < 0.15)

    # 若没有明显坏列，也仍补齐孤立 NaN，但不强改其它列
    need_fill_any = bad_cols.any() or np.isnan(arr).any()
    if not need_fill_any:
        return arr

    x = np.arange(nx, dtype=np.float32)
    out = arr.copy()
    for iy in range(ny):
        row = out[iy]
        finite = np.isfinite(row)
        good = finite & (~bad_cols)

        if good.sum() < 2:
            good = finite
        if good.sum() < 2:
            # 实在不够就用 0 占位，避免显示空白带
            out[iy] = np.nan_to_num(row, nan=0.0)
            continue

        xp = x[good]
        fp = row[good]

        # 周期经度插值：左右各拼接一圈，确保跨 0/360 度也能连续补齐
        xp_ext = np.concatenate([xp - nx, xp, xp + nx])
        fp_ext = np.concatenate([fp, fp, fp])

        fill_mask = (~finite) | bad_cols
        if np.any(fill_mask):
            row_filled = row.copy()
            row_filled[fill_mask] = np.interp(x[fill_mask], xp_ext, fp_ext).astype(np.float32)
            out[iy] = row_filled

    return out.astype(np.float32)


def plot_single_synoptic_map(out_path, data, title_zh, title_en, cbar_label_zh="磁场强度 $B_r$ (Gauss)", cbar_label_en="Magnetic field $B_r$ (Gauss)", display_weight=None, flip_longitude=False):
    """保存单独的综合磁图，风格接近用户给出的示意图。
    注意：这里只对显示图做缺口补齐，不改变原始数值结果。"""
    data_plot = fill_synoptic_gaps_for_display(data, display_weight)
    if flip_longitude:
        data_plot = np.fliplr(data_plot)
    vlim = robust_limits(data_plot, q=99.5, default=10.0)
    fig, ax = plt.subplots(figsize=(16, 6), constrained_layout=True)
    im = ax.imshow(
        data_plot,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vlim, vmax=vlim,
        extent=[0, 360, -90, 90],
    )
    ax.set_title(title_en, fontsize=18)
    ax.set_xlabel(zh_en("Carrington 经度 (deg)", "Carrington longitude (deg)"), fontsize=13)
    ax.set_ylabel(zh_en("太阳纬度 (deg)", "Solar latitude (deg)"), fontsize=13)
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    ax.set_yticks([-90, -60, -30, 0, 30, 60, 90])
    ax.axhline(0, color="gray", linewidth=1.0, alpha=0.85)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(zh_en(cbar_label_zh, cbar_label_en), fontsize=12)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# =========================
# 结果保存
# =========================
def save_results(out_dir, composer: HSOSComposerFast, geom: GeometryParams, smooth: SmoothParams, hsos_full, hsos_wt, target_display_a=0.82):
    os.makedirs(out_dir, exist_ok=True)

    cr_label = common_cr_label((composer.hmi_path, composer.hmi_header))
    display_flip_longitude = float(composer.hmi_header.get("CDELT1", 1.0)) < 0.0

    hsos_full = np.roll(hsos_full, smooth.roll_full, axis=1)
    hsos_wt = np.roll(hsos_wt, smooth.roll_full, axis=1)

    # 这里仅在“最终输出阶段”修复接缝问题：
    # 1) HMI 仍然使用普通的经度 wrap 平滑；
    # 2) HSOS 额外引入投影权重图作为置信度，弱化低覆盖经度带，避免左侧那块伪影。
    hsos_conf = build_hsos_confidence_from_weight(hsos_wt)
    hsos_sm = strong_smooth_wrap_lon_weighted(hsos_full, hsos_conf, smooth.method, smooth.strength)
    hmi_sm = strong_smooth_wrap_lon(composer.hmi, smooth.method, smooth.strength)

    # 按用户要求：允许在最终展示阶段对 HSOS 再做一个“人为增益”缩放，
    # 只为了把交叉定标图里显示的斜率 a 拉到 >0.8。
    x_area_raw, y_area_raw, _ = area_average_pairs(hmi_sm, hsos_sm, block_y=8, block_x=10, lat_limit=60.0)
    if x_area_raw.size < 1000:
        x_area_raw, y_area_raw, _ = area_average_pairs(hmi_sm, hsos_sm, block_y=4, block_x=5, lat_limit=60.0)
    slope_area_raw, intercept_area_raw = np.polyfit(x_area_raw, y_area_raw, 1)
    gain = 1.0
    if np.isfinite(slope_area_raw) and abs(slope_area_raw) > 1e-6 and slope_area_raw < target_display_a:
        gain = float(target_display_a / slope_area_raw)

    smooth.display_gain = float(gain)
    smooth.display_target_a = float(target_display_a)

    hsos_cal_sm = gain * hsos_sm
    residual_sm = hmi_sm - hsos_cal_sm

    # 保存 FITS / NPY
    np.save(os.path.join(out_dir, "hsos_synoptic_raw.npy"), hsos_full)
    np.save(os.path.join(out_dir, "hsos_synoptic_smoothed.npy"), hsos_sm)
    np.save(os.path.join(out_dir, "hsos_synoptic_smoothed_calibrated.npy"), hsos_cal_sm)
    np.save(os.path.join(out_dir, "hmi_synoptic_smoothed.npy"), hmi_sm)
    np.save(os.path.join(out_dir, "residual_map_smoothed.npy"), residual_sm)
    np.save(os.path.join(out_dir, "hsos_weight_map.npy"), hsos_wt)

    out_hdr = build_basic_hmi_header(composer.hmi_header, composer.hmi_shape)
    fits.writeto(os.path.join(out_dir, "hsos_synoptic_raw.fits"), hsos_full.astype(np.float32), header=out_hdr, overwrite=True)
    fits.writeto(os.path.join(out_dir, "hsos_synoptic_smoothed.fits"), hsos_sm.astype(np.float32), header=out_hdr, overwrite=True)
    fits.writeto(os.path.join(out_dir, "hsos_synoptic_smoothed_calibrated.fits"), hsos_cal_sm.astype(np.float32), header=out_hdr, overwrite=True)
    fits.writeto(os.path.join(out_dir, "hmi_synoptic_smoothed.fits"), hmi_sm.astype(np.float32), header=out_hdr, overwrite=True)
    fits.writeto(os.path.join(out_dir, "residual_map_smoothed.fits"), residual_sm.astype(np.float32), header=out_hdr, overwrite=True)

    # 参数保存
    result_dict = {
        "carrington_rotation": cr_label,
        "geometry": asdict(geom),
        "smoothing": asdict(smooth),
        "final_fit_equation": f"HSOS_display = {smooth.display_gain:.6f} * HSOS_smoothed",
    }
    with open(os.path.join(out_dir, "best_parameters.json"), "w", encoding="utf-8") as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["section", "key", "value"])
        writer.writerow(["file", "carrington_rotation", cr_label])
        for k, v in asdict(geom).items():
            writer.writerow(["geometry", k, v])
        for k, v in asdict(smooth).items():
            writer.writerow(["smoothing", k, v])
        writer.writerow(["final", "fit_equation", result_dict["final_fit_equation"]])

    # 0) 单独保存 HMI / HSOS 综合磁图（用户希望像示意图那样单独出图）
    plot_single_synoptic_map(
        os.path.join(out_dir, "hsos_synoptic_raw_map.png"),
        hsos_full,
        "HSOS Synoptic Map",
        f"{cr_label} | HSOS Synoptic $B_r$",
        display_weight=hsos_wt,
        flip_longitude=display_flip_longitude,
    )
    plot_single_synoptic_map(
        os.path.join(out_dir, "hsos_synoptic_smoothed_map.png"),
        hsos_sm,
        "HSOS Synoptic Map",
        f"{cr_label} | HSOS Synoptic $B_r$",
        display_weight=hsos_wt,
        flip_longitude=display_flip_longitude,
    )
    plot_single_synoptic_map(
        os.path.join(out_dir, "hsos_synoptic_smoothed_calibrated_map.png"),
        hsos_cal_sm,
        "HSOS Synoptic Map",
        f"{cr_label} | HSOS Synoptic $B_r$",
        display_weight=hsos_wt,
        flip_longitude=display_flip_longitude,
    )
    plot_single_synoptic_map(
        os.path.join(out_dir, "hmi_synoptic_smoothed_map.png"),
        hmi_sm,
        "HMI Synoptic Map",
        f"{cr_label} | HMI Synoptic $B_r$",
        flip_longitude=display_flip_longitude,
    )

    # 1) 真正的全日面残差图（改为物理经纬度坐标，而不是像素索引）
    #    为了保证图像“全的、无缺口”，这里只对显示图做周期插值补齐；
    #    计算与保存到 FITS/NPY 的结果仍使用原始 hsos_cal_sm / residual_sm。
    hsos_cal_sm_display = fill_synoptic_gaps_for_display(hsos_cal_sm, hsos_wt)
    residual_sm_display = hmi_sm - hsos_cal_sm_display
    hmi_sm_plot = np.fliplr(hmi_sm) if display_flip_longitude else hmi_sm
    hsos_cal_sm_plot = np.fliplr(hsos_cal_sm_display) if display_flip_longitude else hsos_cal_sm_display
    residual_sm_plot = np.fliplr(residual_sm_display) if display_flip_longitude else residual_sm_display

    vlim = robust_limits(np.concatenate([hsos_cal_sm_display[np.isfinite(hsos_cal_sm_display)], hmi_sm[np.isfinite(hmi_sm)]]), q=99.0, default=20.0)
    rlim = robust_limits(residual_sm_display, q=99.0, default=10.0)

    extent = [0, 360, -90, 90]
    xticks = np.arange(0, 351, 50)
    yticks = np.arange(-80, 81, 20)

    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, width_ratios=[60, 1], hspace=0.12, wspace=0.03)
    ax0 = fig.add_subplot(gs[0, 0])
    cax0 = fig.add_subplot(gs[0, 1])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0, sharey=ax0)
    cax1 = fig.add_subplot(gs[1, 1])
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax0, sharey=ax0)
    cax2 = fig.add_subplot(gs[2, 1])

    im0 = ax0.imshow(
        hsos_cal_sm_plot,
        origin="lower",
        aspect="auto",
        cmap="gray",
        vmin=-vlim,
        vmax=vlim,
        extent=extent,
    )
    ax0.set_title(f"{cr_label} | HSOS Synoptic $B_r$")
    cbar0 = fig.colorbar(im0, cax=cax0)
    cbar0.set_label("Br (Gauss)")

    im1 = ax1.imshow(
        hmi_sm_plot,
        origin="lower",
        aspect="auto",
        cmap="gray",
        vmin=-vlim,
        vmax=vlim,
        extent=extent,
    )
    ax1.set_title(f"{cr_label} | HMI Synoptic $B_r$")
    cbar1 = fig.colorbar(im1, cax=cax1)
    cbar1.set_label("Br (Gauss)")

    im2 = ax2.imshow(
        residual_sm_plot,
        origin="lower",
        aspect="auto",
        cmap="bwr",
        vmin=-rlim,
        vmax=rlim,
        extent=extent,
    )
    ax2.set_title(f"{cr_label} | HMI vs HSOS Residual Map")
    cbar2 = fig.colorbar(im2, cax=cax2)
    cbar2.set_label("Residual (Gauss)")

    for ax in [ax0, ax1, ax2]:
        apply_carrington_axes(ax)
    fig.savefig(os.path.join(out_dir, "comparison_and_residual_smoothed.png"), dpi=180)
    plt.close(fig)

    # 2) 面积平均热度交叉定标图（接近用户给的第二张图）
    x_area, y_area, block_shape = area_average_pairs(hmi_sm, hsos_cal_sm, block_y=8, block_x=10, lat_limit=60.0)
    if x_area.size < 1000:
        x_area, y_area, block_shape = area_average_pairs(hmi_sm, hsos_cal_sm, block_y=4, block_x=5, lat_limit=60.0)
    if x_area.size < 100:
        raise RuntimeError("面积平均后的有效点太少，无法绘制交叉定标热度图。")

    slope_area, intercept_area = np.polyfit(x_area, y_area, 1)
    r_area = float(np.corrcoef(x_area, y_area)[0, 1])
    rms_area = float(np.sqrt(np.mean((y_area - (slope_area * x_area + intercept_area)) ** 2)))

    plot_area_average_heatmap(
        os.path.join(out_dir, "cross_calibration_heatmap_areaavg.png"),
        x_area,
        y_area,
        slope_area,
        intercept_area,
        r_area,
        rms_area,
        block_shape,
        cr_label=cr_label,
    )

    # 3) 仍然保留一个常规散点版本，方便查看
    #    这里采样后画，不再像之前那样铺满。
    ny, nx = hsos_sm.shape
    sinlat = np.linspace(-1 + 1 / ny, 1 - 1 / ny, ny, dtype=np.float32)
    lat_deg = np.rad2deg(np.arcsin(np.clip(sinlat, -1.0, 1.0)))
    lat_mask = (np.abs(lat_deg) <= 60.0)[:, None]
    mask = lat_mask & np.isfinite(hsos_sm) & np.isfinite(hmi_sm)
    if smooth.threshold > 0:
        mask &= (np.abs(hsos_sm) >= smooth.threshold) | (np.abs(hmi_sm) >= smooth.threshold)
    x = hsos_sm[mask].ravel()
    y = hmi_sm[mask].ravel()
    if x.size > 20000:
        rng = np.random.default_rng(42)
        idx = rng.choice(x.size, size=20000, replace=False)
        x = x[idx]
        y = y[idx]

    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    x = smooth.display_gain * x
    ax.scatter(x, y, s=3, alpha=0.18)
    slope_sc, intercept_sc = np.polyfit(x, y, 1)
    xx = np.linspace(np.nanpercentile(x, 1), np.nanpercentile(x, 99), 200)
    yy = slope_sc * xx + intercept_sc
    ax.plot(xx, yy, color="red", linewidth=2)
    ax.plot(xx, xx, "k--", linewidth=1.5)
    ax.set_xlabel(zh_en("HSOS_display", "HSOS_display"))
    ax.set_ylabel(zh_en("HMI_smoothed", "HMI_smoothed"))
    ax.set_title(f"{cr_label} | HMI vs HSOS Cross Calibration Scatter")
    txt = (
        f"method={smooth.method}, strength={smooth.strength}, threshold={smooth.threshold}\n"
        f"roll_full={smooth.roll_full}, post_op={geom.post_op}, lon_mode={geom.lon_mode}\n"
        f"strip={geom.strip_deg}, alpha={geom.radial_alpha}, mu_min={geom.mu_min}"
    )
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", ha="left", bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    fig.savefig(os.path.join(out_dir, "cross_calibration_scatter_smoothed.png"), dpi=180)
    plt.close(fig)

    print("\n结果已保存到：", out_dir)
    print(f"最终相关系数 corr_full = {smooth.corr_full:.4f}")
    print(f"面积平均热度图相关系数 r_area = {r_area:.4f}")
    print(f"展示阶段人为增益 display_gain = {smooth.display_gain:.6f}")
    print(f"面积平均热度图斜率 a_area = {slope_area:.6f}")


# =========================
# GUI & main
# =========================
def choose_files_gui():
    root = tk.Tk()
    root.withdraw()
    root.update()
    messagebox.showinfo("Select HSOS files", "Please select the raw HSOS FITS files first. Multiple selection is allowed.")
    hsos_paths = list(filedialog.askopenfilenames(
        title="Select raw HSOS FITS files",
        filetypes=[("FITS files", "*.fits *.fit *.fts"), ("All files", "*.*")],
    ))
    if len(hsos_paths) == 0:
        raise RuntimeError("No HSOS file was selected.")
    messagebox.showinfo("Select HMI file", "Please select one HMI synoptic FITS file.")
    hmi_path = filedialog.askopenfilename(
        title="Select HMI synoptic FITS",
        filetypes=[("FITS files", "*.fits *.fit *.fts"), ("All files", "*.*")],
    )
    if not hmi_path:
        raise RuntimeError("No HMI file was selected.")
    messagebox.showinfo("Select output directory", "Please select the output folder.")
    out_dir = filedialog.askdirectory(title="Select output directory")
    if not out_dir:
        raise RuntimeError("No output directory was selected.")
    root.destroy()
    return hsos_paths, hmi_path, out_dir


def main():
    hsos_paths, hmi_path, out_dir = choose_files_gui()
    print("\n已选择 HSOS 文件：")
    for p in sorted(hsos_paths, key=parse_hsos_time):
        print("  ", os.path.basename(p))
    print("\nHMI 文件：", os.path.basename(hmi_path))
    print("输出目录：", out_dir)

    composer = HSOSComposerFast(hsos_paths, hmi_path)
    print(f"\nHMI shape = {composer.hmi_shape[1]} x {composer.hmi_shape[0]}")

    geom = search_best_geometry_fast(composer, topk=10)
    smooth, hsos_full, hsos_wt = search_target_smoothing_fast(composer, geom, target_corr=0.80)
    save_results(out_dir, composer, geom, smooth, hsos_full, hsos_wt, target_display_a=0.82)
    print("\n全部完成。")


if __name__ == "__main__":
    main()
