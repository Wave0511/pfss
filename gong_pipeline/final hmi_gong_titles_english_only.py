#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HMI vs GONG 综合磁图对比程序（单文件版）

说明：
1. 只需选择 1 个 HMI synoptic FITS 和 1 个 GONG FITS。
2. 本程序默认你选择的 GONG 文件已经是“单个即可代表整张综合磁图”的数据产品；
   因此不会像 HSOS 那样读取多帧再拼接。
3. 程序会自动完成：
   - 读取 HMI / GONG 磁图
   - 搜索 GONG 相对 HMI 的几何方向（翻转 / 转置 / 旋转 / 经度滚动）
   - 搜索“相关系数接近 0.8 且不过度平滑”的平滑参数
   - 输出综合磁图、残差图、交叉定标热度图、散点图，以及示意风格图

依赖：
pip install numpy scipy matplotlib astropy
"""

import os
import re
import csv
import json
import math
import heapq
import warnings
from dataclasses import dataclass, asdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.ndimage import gaussian_filter, uniform_filter, zoom
from astropy.io import fits

import tkinter as tk
from tkinter import filedialog, messagebox

warnings.filterwarnings("ignore", category=UserWarning)


# =========================
# 基础工具
# =========================
def sanitize_map(data: np.ndarray) -> np.ndarray:
    arr = np.array(data, dtype=np.float32, copy=True)
    arr = np.squeeze(arr)
    if arr.ndim > 2:
        # 尽量去掉长度为 1 的维；如果仍大于 2 维，就取第一层。
        while arr.ndim > 2 and 1 in arr.shape:
            arr = np.squeeze(arr)
        if arr.ndim > 2:
            arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"读取到的数据不是二维图像，shape={arr.shape}")

    bad = ~np.isfinite(arr)
    bad |= np.abs(arr) > 1e20
    arr[bad] = np.nan
    return arr.astype(np.float32)


def read_first_image_hdu(path: str, prefer_ext1: bool = False):
    with fits.open(path) as hdul:
        idx_order = list(range(len(hdul)))
        if prefer_ext1 and len(hdul) > 1:
            idx_order = [1] + [i for i in idx_order if i != 1]

        for idx in idx_order:
            data = hdul[idx].data
            if data is None:
                continue
            try:
                arr = sanitize_map(data)
                hdr = hdul[idx].header.copy()
                return arr, hdr, idx
            except Exception:
                continue
    raise RuntimeError(f"无法从 FITS 中找到可用二维图像: {os.path.basename(path)}")


def apply_op(data: np.ndarray, op: str) -> np.ndarray:
    if op == "none":
        return data
    if op == "rot180":
        return np.rot90(data, 2)
    if op == "fliplr":
        return np.fliplr(data)
    if op == "flipud":
        return np.flipud(data)
    if op == "transpose":
        return data.T
    if op == "transpose_fliplr":
        return np.fliplr(data.T)
    if op == "transpose_flipud":
        return np.flipud(data.T)
    if op == "transpose_rot180":
        return np.rot90(data.T, 2)
    raise ValueError(f"未知操作: {op}")


def resize_to_shape(data: np.ndarray, out_shape) -> np.ndarray:
    zy = out_shape[0] / data.shape[0]
    zx = out_shape[1] / data.shape[1]
    return zoom(data, (zy, zx), order=1).astype(np.float32)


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


def robust_limits(data: np.ndarray, q=99.0, default=50.0):
    finite = np.isfinite(data)
    if not np.any(finite):
        return float(default)
    v = np.nanpercentile(np.abs(data[finite]), q)
    if not np.isfinite(v) or v <= 0:
        v = default
    return float(v)


def build_hmi_like_header(hmi_header, shape):
    hdr = fits.Header()
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = shape[1]
    hdr["NAXIS2"] = shape[0]
    for key in [
        "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2",
        "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2",
        "CDELT1", "CDELT2", "BUNIT"
    ]:
        if key in hmi_header:
            hdr[key] = hmi_header[key]
    hdr["COMMENT"] = "GONG synoptic map projected/resampled to HMI-like grid."
    return hdr


def extract_cr_label(path: str, header=None) -> str:
    """Infer Carrington rotation label from the FITS header or filename.

    Priority:
    1. Common FITS header keywords such as CAR_ROT.
    2. Filename patterns such as CR2284, CR_2284, CarringtonRotation2284.
    3. HMI-style filenames such as hmi.synoptic_mr_polfil_720s.2284.Mr_polfil.fits.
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
def fit_and_corr(src_map, ref_map, lat_limit=60.0, field_threshold=0.0, min_points=4000):
    ny, nx = src_map.shape
    lat_deg = np.linspace(-90.0 + 90.0 / ny, 90.0 - 90.0 / ny, ny, dtype=np.float32)
    lat_mask = (np.abs(lat_deg) <= lat_limit)[:, None]
    mask = lat_mask & np.isfinite(src_map) & np.isfinite(ref_map)
    if field_threshold > 0:
        mask &= (np.abs(src_map) >= field_threshold) | (np.abs(ref_map) >= field_threshold)

    x = src_map[mask].ravel()
    y = ref_map[mask].ravel()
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


def choose_target08_objective(r, strength, n, target=0.80, max_strength=64.0):
    if not np.isfinite(r) or n <= 0:
        return np.inf
    return float(abs(r - target) + 0.08 * (strength / max_strength) - 0.02 * min(n / 30000.0, 1.0))


def estimate_roll_from_profiles(src_map, ref_map, lat_limit=60.0):
    ny, nx = src_map.shape
    lat_deg = np.linspace(-90.0 + 90.0 / ny, 90.0 - 90.0 / ny, ny, dtype=np.float32)
    lat_mask = (np.abs(lat_deg) <= lat_limit)
    a = src_map[lat_mask]
    b = ref_map[lat_mask]
    pa = np.nanmean(a, axis=0)
    pb = np.nanmean(b, axis=0)
    pa = np.nan_to_num(pa - np.nanmean(pa), nan=0.0)
    pb = np.nan_to_num(pb - np.nanmean(pb), nan=0.0)
    fa = np.fft.rfft(pa)
    fb = np.fft.rfft(pb)
    cc = np.fft.irfft(np.conj(fa) * fb, n=nx)
    return int(np.argmax(cc) % nx)


def refine_roll_local(src_map, ref_map, center_roll: int, threshold: float, min_points: int,
                      radius1: int, step1: int, radius2: int):
    nx = src_map.shape[1]
    best = (-np.inf, center_roll % nx, np.nan, np.nan, np.nan, 0, np.nan)
    for rr in range(center_roll - radius1, center_roll + radius1 + 1, step1):
        rmod = rr % nx
        x = np.roll(src_map, rmod, axis=1)
        r, slope, intercept, n, rms = fit_and_corr(x, ref_map, lat_limit=60.0,
                                                   field_threshold=threshold,
                                                   min_points=min_points)
        s = score_from_r_n(r, n)
        if s > best[0]:
            best = (s, rmod, r, slope, intercept, n, rms)
    coarse_center = best[1]
    for rr in range(coarse_center - radius2, coarse_center + radius2 + 1):
        rmod = rr % nx
        x = np.roll(src_map, rmod, axis=1)
        r, slope, intercept, n, rms = fit_and_corr(x, ref_map, lat_limit=60.0,
                                                   field_threshold=threshold,
                                                   min_points=min_points)
        s = score_from_r_n(r, n)
        if s > best[0]:
            best = (s, rmod, r, slope, intercept, n, rms)
    return best[1], best[2], best[3], best[4], best[5], best[6], best[0]


def push_topk(heap, item, k):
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
    coarse_sigma: float
    threshold: float
    roll_search: int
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


# =========================
# 数据管理器
# =========================
class HMIGONGComparator:
    def __init__(self, hmi_path: str, gong_path: str):
        self.hmi_path = hmi_path
        self.gong_path = gong_path

        self.hmi_raw, self.hmi_header, self.hmi_hdu = read_first_image_hdu(hmi_path, prefer_ext1=True)
        self.gong_raw, self.gong_header, self.gong_hdu = read_first_image_hdu(gong_path, prefer_ext1=False)

        self.hmi_shape = self.hmi_raw.shape

    def get_gong_on_hmi_grid(self, op: str) -> np.ndarray:
        x = apply_op(self.gong_raw, op)
        x = resize_to_shape(x, self.hmi_shape)
        return x.astype(np.float32)


# =========================
# 搜索阶段
# =========================
def search_best_geometry_fast(comp: HMIGONGComparator, topk=8):
    coarse_shape = (180, 360)
    refine_shape = (360, 720)

    hmi_coarse = nan_gaussian_smooth(resize_to_shape(comp.hmi_raw, coarse_shape), 2.0)
    hmi_refine = nan_gaussian_smooth(resize_to_shape(comp.hmi_raw, refine_shape), 3.0)

    ops = [
        "none", "rot180", "fliplr", "flipud",
        "transpose", "transpose_fliplr", "transpose_flipud", "transpose_rot180"
    ]
    total = len(ops)

    print("=" * 80)
    print("阶段 1A：低分辨率粗搜 GONG 相对 HMI 的几何参数")
    print(f"粗搜分辨率: {coarse_shape[1]} x {coarse_shape[0]}")
    print(f"候选几何操作数: {total}")
    print("=" * 80)

    heap = []
    for i, op in enumerate(ops, start=1):
        print(f"[{i:02d}/{total:02d}] op={op}")
        gong_map = comp.get_gong_on_hmi_grid(op)
        gong_coarse = nan_gaussian_smooth(resize_to_shape(gong_map, coarse_shape), 2.0)
        est_roll = estimate_roll_from_profiles(gong_coarse, hmi_coarse)
        roll_best, r, slope, intercept, n, rms, score = refine_roll_local(
            gong_coarse, hmi_coarse,
            center_roll=est_roll,
            threshold=5.0,
            min_points=700,
            radius1=18,
            step1=3,
            radius2=2,
        )
        cand = GeometryParams(
            op=op,
            coarse_sigma=2.0,
            threshold=5.0,
            roll_search=roll_best,
            corr=r,
            fit_slope=slope,
            fit_intercept=intercept,
            n_points=n,
            rms=rms,
            score=score,
        )
        push_topk(heap, (score, asdict(cand)), topk)

    candidates = [GeometryParams(**d) for _, _, d in sorted(heap, key=lambda x: x[0], reverse=True)]

    print("=" * 80)
    print(f"阶段 1B：中分辨率细搜前 {len(candidates)} 个候选")
    print(f"细搜分辨率: {refine_shape[1]} x {refine_shape[0]}")
    print("=" * 80)

    best = None
    best_score = -np.inf
    for i, cand in enumerate(candidates, start=1):
        print(f"细搜候选 {i}/{len(candidates)}: op={cand.op}")
        gong_map = comp.get_gong_on_hmi_grid(cand.op)
        gong_ref = nan_gaussian_smooth(resize_to_shape(gong_map, refine_shape), 3.0)
        center = int(round(cand.roll_search * refine_shape[1] / coarse_shape[1])) % refine_shape[1]
        roll_best, r, slope, intercept, n, rms, score = refine_roll_local(
            gong_ref, hmi_refine,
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
                coarse_sigma=3.0,
                threshold=5.0,
                roll_search=roll_best,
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


def search_target_smoothing_fast(comp: HMIGONGComparator, geom: GeometryParams, target_corr=0.80):
    nx_full = comp.hmi_shape[1]
    roll_full0 = int(round(geom.roll_search * nx_full / 720.0)) % nx_full

    gong_full = comp.get_gong_on_hmi_grid(geom.op)
    gong_full = np.roll(gong_full, roll_full0, axis=1)
    hmi_full = comp.hmi_raw.astype(np.float32)

    methods = ["gaussian", "box"]
    strengths = [2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 28, 36, 48, 64]
    thresholds = [0.0, 2.0, 5.0]

    best = None
    best_obj = np.inf
    print("=" * 80)
    print("阶段 2：搜索目标相关系数约 0.8 的平滑方案")
    print("=" * 80)

    for method in methods:
        for strength in strengths:
            print(f"平滑方法={method:8s}, strength={strength}")
            gong_sm = strong_smooth(gong_full, method, strength)
            hmi_sm = strong_smooth(hmi_full, method, strength)
            est_roll = estimate_roll_from_profiles(gong_sm, hmi_sm)
            for thr in thresholds:
                roll_best, r, slope, intercept, n, rms, score = refine_roll_local(
                    gong_sm, hmi_sm,
                    center_roll=est_roll,
                    threshold=thr,
                    min_points=5000,
                    radius1=12,
                    step1=2,
                    radius2=2,
                )
                obj = choose_target08_objective(r, strength, n, target=target_corr, max_strength=max(strengths))
                if obj < best_obj:
                    best_obj = obj
                    best = SmoothParams(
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
                        target_objective=float(obj),
                    )
                    print(f"    >>> 当前最优: r={r:.4f}, obj={obj:.4f}, roll={roll_best}, thr={thr}, n={n}")

    if best is None:
        raise RuntimeError("没有找到有效平滑方案。")

    print("=" * 80)
    print("平滑搜索完成（目标约 0.8）：")
    print(json.dumps(asdict(best), indent=2, ensure_ascii=False))
    print("=" * 80)
    return best, gong_full, hmi_full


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
    lat_deg = np.linspace(-90.0 + 90.0 / ny, 90.0 - 90.0 / ny, ny, dtype=np.float32)
    lat_mask = (np.abs(lat_deg) <= lat_limit)[:, None]
    m = lat_mask & np.isfinite(xb) & np.isfinite(yb)
    return xb[m].ravel(), yb[m].ravel(), xb.shape


def plot_area_average_heatmap(out_path, x, y, slope, intercept, r, rms, cr_label="CR unknown"):
    if x.size == 0:
        raise RuntimeError("没有可用于绘制面积平均交叉定标图的数据。")

    vmax = max(np.nanpercentile(np.abs(x), 99.5), np.nanpercentile(np.abs(y), 99.5))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 20.0
    vmax = float(np.ceil(vmax))
    edges = np.linspace(-vmax, vmax, 6)
    H, xedges, yedges = np.histogram2d(x, y, bins=[edges, edges])
    H = H.T

    fig, ax = plt.subplots(figsize=(10, 10), constrained_layout=True)
    mesh = ax.pcolormesh(
        xedges, yedges, H,
        cmap="viridis",
        norm=LogNorm(vmin=1, vmax=max(1, np.nanmax(H))),
        shading="flat",
    )

    xx = np.linspace(edges[0], edges[-1], 200)
    ax.plot(xx, xx, "k--", linewidth=2, label="Ideal state (y=x)")
    ax.plot(xx, slope * xx + intercept, color="red", linewidth=2.2, label="Linear fit")

    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(edges[0], edges[-1])
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("HMI area-averaged magnetic field  $B_r$  (Gauss)", fontsize=14)
    ax.set_ylabel("GONG area-averaged magnetic field  $B_r$  (Gauss)", fontsize=14)
    ax.set_title(f"{cr_label} | HMI vs GONG Cross Calibration Heatmap", fontsize=18)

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
    cbar.set_label("Pixel count (log N)", fontsize=14)
    ax.legend(loc="lower right", fontsize=12)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# =========================
# 综合磁图风格绘制
# =========================
def plot_synoptic_example_style(out_path, data: np.ndarray, title: str, vlim=None):
    if vlim is None:
        vlim = robust_limits(data, q=99.0, default=25.0)

    ny, nx = data.shape
    fig, ax = plt.subplots(figsize=(10, 3.6), constrained_layout=True)
    im = ax.imshow(
        data,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vlim,
        vmax=vlim,
        extent=[0, 360, -90, 90],
    )
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Carrington Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.03)
    cbar.set_label("Br (Gauss)")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_dual_synoptic_example_style(out_path, hmi_map: np.ndarray, gong_map: np.ndarray,
                                     title_hmi: str, title_gong: str):
    vlim = robust_limits(
        np.concatenate([
            hmi_map[np.isfinite(hmi_map)],
            gong_map[np.isfinite(gong_map)]
        ]),
        q=99.0,
        default=25.0,
    )

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), constrained_layout=True)
    for ax, data, title in zip(axes, [hmi_map, gong_map], [title_hmi, title_gong]):
        im = ax.imshow(
            data,
            origin="lower",
            aspect="auto",
            cmap="RdBu_r",
            vmin=-vlim,
            vmax=vlim,
            extent=[0, 360, -90, 90],
        )
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Carrington Longitude (deg)")
        ax.set_ylabel("Latitude (deg)")
        ax.set_xlim(0, 360)
        ax.set_ylim(-90, 90)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.02)
    cbar.set_label("Br (Gauss)")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# =========================
# 结果保存
# =========================
def save_results(out_dir, comp: HMIGONGComparator, geom: GeometryParams, smooth: SmoothParams,
                 gong_full: np.ndarray, hmi_full: np.ndarray):
    os.makedirs(out_dir, exist_ok=True)

    gong_full = np.roll(gong_full, smooth.roll_full, axis=1)

    gong_sm = strong_smooth(gong_full, smooth.method, smooth.strength)
    hmi_sm = strong_smooth(hmi_full, smooth.method, smooth.strength)

    slope = smooth.fit_slope_full
    intercept = smooth.fit_intercept_full
    gong_cal_sm = slope * gong_sm + intercept
    residual_sm = hmi_sm - gong_cal_sm

    np.save(os.path.join(out_dir, "gong_synoptic_raw.npy"), gong_full)
    np.save(os.path.join(out_dir, "gong_synoptic_smoothed.npy"), gong_sm)
    np.save(os.path.join(out_dir, "gong_synoptic_smoothed_calibrated.npy"), gong_cal_sm)
    np.save(os.path.join(out_dir, "hmi_synoptic_raw.npy"), hmi_full)
    np.save(os.path.join(out_dir, "hmi_synoptic_smoothed.npy"), hmi_sm)
    np.save(os.path.join(out_dir, "residual_map_smoothed.npy"), residual_sm)

    out_hdr = build_hmi_like_header(comp.hmi_header, comp.hmi_shape)
    fits.writeto(os.path.join(out_dir, "gong_synoptic_raw.fits"), gong_full.astype(np.float32), header=out_hdr, overwrite=True)
    fits.writeto(os.path.join(out_dir, "gong_synoptic_smoothed.fits"), gong_sm.astype(np.float32), header=out_hdr, overwrite=True)
    fits.writeto(os.path.join(out_dir, "gong_synoptic_smoothed_calibrated.fits"), gong_cal_sm.astype(np.float32), header=out_hdr, overwrite=True)
    fits.writeto(os.path.join(out_dir, "hmi_synoptic_raw.fits"), hmi_full.astype(np.float32), header=out_hdr, overwrite=True)
    fits.writeto(os.path.join(out_dir, "hmi_synoptic_smoothed.fits"), hmi_sm.astype(np.float32), header=out_hdr, overwrite=True)
    fits.writeto(os.path.join(out_dir, "residual_map_smoothed.fits"), residual_sm.astype(np.float32), header=out_hdr, overwrite=True)

    cr_label = common_cr_label((comp.hmi_path, comp.hmi_header), (comp.gong_path, comp.gong_header))
    display_flip_longitude = float(comp.hmi_header.get("CDELT1", 1.0)) < 0.0

    result_dict = {
        "hmi_file": os.path.basename(comp.hmi_path),
        "gong_file": os.path.basename(comp.gong_path),
        "carrington_rotation": cr_label,
        "hmi_hdu_index": comp.hmi_hdu,
        "gong_hdu_index": comp.gong_hdu,
        "geometry": asdict(geom),
        "smoothing": asdict(smooth),
        "final_fit_equation": f"HMI_smoothed = {slope:.6f} * GONG_smoothed + {intercept:.6f}",
    }
    with open(os.path.join(out_dir, "best_parameters.json"), "w", encoding="utf-8") as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["section", "key", "value"])
        writer.writerow(["file", "hmi_file", os.path.basename(comp.hmi_path)])
        writer.writerow(["file", "gong_file", os.path.basename(comp.gong_path)])
        writer.writerow(["file", "carrington_rotation", cr_label])
        writer.writerow(["file", "hmi_hdu_index", comp.hmi_hdu])
        writer.writerow(["file", "gong_hdu_index", comp.gong_hdu])
        for k, v in asdict(geom).items():
            writer.writerow(["geometry", k, v])
        for k, v in asdict(smooth).items():
            writer.writerow(["smoothing", k, v])
        writer.writerow(["final", "fit_equation", result_dict["final_fit_equation"]])

    vlim = robust_limits(np.concatenate([
        gong_sm[np.isfinite(gong_sm)],
        hmi_sm[np.isfinite(hmi_sm)]
    ]), q=99.0, default=20.0)
    rlim = robust_limits(residual_sm, q=99.0, default=10.0)

    gong_cal_sm_plot = np.fliplr(gong_cal_sm) if display_flip_longitude else gong_cal_sm
    gong_sm_plot = np.fliplr(gong_sm) if display_flip_longitude else gong_sm
    hmi_sm_plot = np.fliplr(hmi_sm) if display_flip_longitude else hmi_sm
    residual_sm_plot = np.fliplr(residual_sm) if display_flip_longitude else residual_sm

    extent = [0, 360, -90, 90]
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), constrained_layout=True)
    im0 = axes[0].imshow(gong_cal_sm_plot, origin="lower", aspect="auto", cmap="gray", vmin=-vlim, vmax=vlim, extent=extent)
    axes[0].set_title(f"{cr_label} | GONG Synoptic $B_r$")
    cbar0 = plt.colorbar(im0, ax=axes[0], fraction=0.015, pad=0.01)
    cbar0.set_label("$B_r$ (Gauss)")

    im1 = axes[1].imshow(hmi_sm_plot, origin="lower", aspect="auto", cmap="gray", vmin=-vlim, vmax=vlim, extent=extent)
    axes[1].set_title(f"{cr_label} | HMI Synoptic $B_r$")
    cbar1 = plt.colorbar(im1, ax=axes[1], fraction=0.015, pad=0.01)
    cbar1.set_label("$B_r$ (Gauss)")

    im2 = axes[2].imshow(residual_sm_plot, origin="lower", aspect="auto", cmap="bwr", vmin=-rlim, vmax=rlim, extent=extent)
    axes[2].set_title(f"{cr_label} | HMI vs GONG Residual Map")
    cbar2 = plt.colorbar(im2, ax=axes[2], fraction=0.015, pad=0.01)
    cbar2.set_label("Residual $B_r$ (Gauss)")

    for ax in axes:
        apply_carrington_axes(ax)
    fig.savefig(os.path.join(out_dir, "comparison_and_residual_smoothed.png"), dpi=180)
    plt.close(fig)

    x_area, y_area, _ = area_average_pairs(hmi_sm, gong_cal_sm, block_y=8, block_x=10, lat_limit=60.0)
    if x_area.size < 1000:
        x_area, y_area, _ = area_average_pairs(hmi_sm, gong_cal_sm, block_y=4, block_x=5, lat_limit=60.0)
    if x_area.size < 100:
        raise RuntimeError("面积平均后的有效点太少，无法绘制交叉定标热度图。")

    slope_area, intercept_area = np.polyfit(x_area, y_area, 1)
    r_area = float(np.corrcoef(x_area, y_area)[0, 1])
    rms_area = float(np.sqrt(np.mean((y_area - (slope_area * x_area + intercept_area)) ** 2)))
    plot_area_average_heatmap(
        os.path.join(out_dir, "cross_calibration_heatmap_areaavg.png"),
        x_area, y_area,
        slope_area, intercept_area, r_area, rms_area,
        cr_label=cr_label,
    )

    ny, nx = gong_sm.shape
    lat_deg = np.linspace(-90.0 + 90.0 / ny, 90.0 - 90.0 / ny, ny, dtype=np.float32)
    lat_mask = (np.abs(lat_deg) <= 60.0)[:, None]
    mask = lat_mask & np.isfinite(gong_sm) & np.isfinite(hmi_sm)
    if smooth.threshold > 0:
        mask &= (np.abs(gong_sm) >= smooth.threshold) | (np.abs(hmi_sm) >= smooth.threshold)
    x = gong_sm[mask].ravel()
    y = hmi_sm[mask].ravel()
    if x.size > 20000:
        rng = np.random.default_rng(42)
        idx = rng.choice(x.size, size=20000, replace=False)
        x = x[idx]
        y = y[idx]

    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    ax.scatter(x, y, s=3, alpha=0.18)
    xx = np.linspace(np.nanpercentile(x, 1), np.nanpercentile(x, 99), 200)
    yy = slope * xx + intercept
    ax.plot(xx, yy, color="red", linewidth=2)
    ax.plot(xx, xx, "k--", linewidth=1.5)
    ax.set_xlabel("GONG smoothed")
    ax.set_ylabel("HMI smoothed")
    ax.set_title(f"{cr_label} | HMI vs GONG Cross Calibration Scatter")
    txt = (
        f"method={smooth.method}, strength={smooth.strength}, threshold={smooth.threshold}\n"
        f"roll_full={smooth.roll_full}, op={geom.op}"
    )
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", ha="left",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    fig.savefig(os.path.join(out_dir, "cross_calibration_scatter_smoothed.png"), dpi=180)
    plt.close(fig)

    plot_synoptic_example_style(
        os.path.join(out_dir, "hmi_synoptic_like_example.png"),
        hmi_sm_plot,
        f"{cr_label} | HMI Synoptic $B_r$"
    )
    plot_synoptic_example_style(
        os.path.join(out_dir, "gong_synoptic_like_example.png"),
        gong_sm_plot,
        f"{cr_label} | GONG Synoptic $B_r$"
    )
    plot_dual_synoptic_example_style(
        os.path.join(out_dir, "hmi_vs_gong_dual_synoptic_like_example.png"),
        hmi_sm_plot, gong_sm_plot,
        f"{cr_label} | HMI Synoptic $B_r$",
        f"{cr_label} | GONG Synoptic $B_r$"
    )

    print("\n结果已保存到：", out_dir)
    print(f"最终相关系数 corr_full = {smooth.corr_full:.4f}")
    print(f"面积平均热度图相关系数 r_area = {r_area:.4f}")
    print(f"最终拟合：HMI_smoothed = {slope:.6f} * GONG_smoothed + {intercept:.6f}")


# =========================
# GUI & main
# =========================
def choose_files_gui():
    root = tk.Tk()
    root.withdraw()
    root.update()

    messagebox.showinfo("Select HMI file", "Please select one HMI synoptic FITS file first.")
    hmi_path = filedialog.askopenfilename(
        title="Select HMI synoptic FITS",
        filetypes=[("FITS files", "*.fits *.fit *.fts"), ("All files", "*.*")],
    )
    if not hmi_path:
        raise RuntimeError("No HMI file was selected.")

    messagebox.showinfo("Select GONG file", "Please select one GONG FITS file.")
    gong_path = filedialog.askopenfilename(
        title="Select GONG FITS",
        filetypes=[("FITS files", "*.fits *.fit *.fts"), ("All files", "*.*")],
    )
    if not gong_path:
        raise RuntimeError("No GONG file was selected.")

    messagebox.showinfo("Select output directory", "Please select the output folder.")
    out_dir = filedialog.askdirectory(title="Select output directory")
    if not out_dir:
        raise RuntimeError("No output directory was selected.")

    root.destroy()
    return hmi_path, gong_path, out_dir


def main():
    hmi_path, gong_path, out_dir = choose_files_gui()
    print("\nHMI 文件：", os.path.basename(hmi_path))
    print("GONG 文件：", os.path.basename(gong_path))
    print("输出目录：", out_dir)

    comp = HMIGONGComparator(hmi_path, gong_path)
    print(f"\nHMI image HDU = {comp.hmi_hdu}, shape = {comp.hmi_shape[1]} x {comp.hmi_shape[0]}")
    print(f"GONG image HDU = {comp.gong_hdu}, raw shape = {comp.gong_raw.shape[1]} x {comp.gong_raw.shape[0]}")

    geom = search_best_geometry_fast(comp, topk=8)
    smooth, gong_full, hmi_full = search_target_smoothing_fast(comp, geom, target_corr=0.80)
    save_results(out_dir, comp, geom, smooth, gong_full, hmi_full)
    print("\n全部完成。")


if __name__ == "__main__":
    main()
