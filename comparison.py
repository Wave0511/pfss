# -*- coding: utf-8 -*-
"""
比较三张 Br 综合磁图（HMI / 2200_out / HSOC）的质量

- 计算每张图的全局统计量（均值、RMS、净磁通不平衡）
- 对比噪声水平（安静太阳区）
- 与 HMI 做逐像素对比（相关系数、线性拟合、RMS 差）
- 画出差值图、散点图、分纬度平均曲线

注意：
1. 假设三张图都是 Carrington 经度 × 太阳纬度，只是分辨率可能不同。
2. 如果 HMI 的纬向分辨率与另外两张不同，会自动插值到 2200_out / HSOC 的网格。
"""

import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt

# ---------- 配置：按你现在在用的文件名 ----------
fname_hmi  = "hmi.synoptic_mr_polfil_720s.2200.Mr_polfil.fits"
fname_map1 = r"2200_out\out.fits"          # 第二张综合磁图
fname_map2 = "hsoc_synoptic_br_cea.fits"   # HSOC 综合磁图

# Br 显示/统计时的裁剪范围
BR_CLIP = 25.0  # Gauss
# “强场区”阈值（用来排除活动区估噪声）
STRONG_TH = 10.0  # Gauss


# ---------- 工具函数 ----------

def load_br(fname):
    """
    读取 FITS：
    - 自动寻找第一个带 2D 图像数据的 HDU（很多 HMI 是 EXT=1 才有图）
    - 返回 (data, header)
    """
    hdul = fits.open(fname)
    img_hdu = None
    img_idx = None

    for i, hdu in enumerate(hdul):
        if hdu.data is not None and np.ndim(hdu.data) == 2:
            img_hdu = hdu
            img_idx = i
            break

    if img_hdu is None:
        hdul.close()
        raise RuntimeError(f"[IO] 文件 {fname} 中没有找到 2D 图像数据 (所有 HDU.data 都是 None)")

    data = img_hdu.data.astype(float)
    header = img_hdu.header
    hdul.close()

    print(f"[IO] {fname}: 使用 HDU[{img_idx}]，shape = {data.shape}")

    # 处理异常值，并裁剪到 ±BR_CLIP
    data = np.where(np.isfinite(data), data, np.nan)
    data = np.clip(data, -BR_CLIP, BR_CLIP)

    return data, header


def get_lat_lon(header, shape):
    """
    根据 FITS WCS 头信息构造纬度 / 经度数组。
    假设：
        CTYPE1 ~ 'CRLN-CEA'
        CTYPE2 ~ 'CRLT-CEA'
    """
    ny, nx = shape

    lon0    = header['CRVAL1']
    dlon    = header['CDELT1']
    lonpix0 = header['CRPIX1']  # 1-based

    lat0    = header['CRVAL2']
    dlat    = header['CDELT2']
    latpix0 = header['CRPIX2']

    x = (np.arange(nx) + 1 - lonpix0) * dlon + lon0
    y = (np.arange(ny) + 1 - latpix0) * dlat + lat0

    lon2d, lat2d = np.meshgrid(x, y)
    return lat2d, lon2d


def regrid_to_target_lat(br_src, hdr_src, hdr_tgt, shape_tgt):
    """
    只在纬度方向把 br_src 插值到目标网格：
    - 经度像素个数必须相同
    - 使用 header 中的纬度坐标做 1D 插值
    """
    ny_t, nx_t = shape_tgt
    ny_s, nx_s = br_src.shape

    if nx_s != nx_t:
        raise RuntimeError("经向像素数不一致，目前只写了同经度网格的插值。")

    lat_src_2d, _ = get_lat_lon(hdr_src, br_src.shape)
    lat_tgt_2d, _ = get_lat_lon(hdr_tgt, shape_tgt)

    lat_src_1d = lat_src_2d[:, 0]   # 长度 ny_s
    lat_tgt_1d = lat_tgt_2d[:, 0]   # 长度 ny_t

    new = np.empty((ny_t, nx_t), dtype=float)
    new[:] = np.nan

    for j in range(nx_t):
        col = br_src[:, j]
        m = np.isfinite(col)
        if m.sum() < 2:
            new[:, j] = np.nan
        else:
            new[:, j] = np.interp(lat_tgt_1d, lat_src_1d[m], col[m])

    return new


def global_stats(br, name=""):
    """打印一张综合磁图的全局统计量"""
    mask = np.isfinite(br)
    x = br[mask]

    mean = np.nanmean(x)
    std  = np.nanstd(x)
    rms  = np.sqrt(np.nanmean(x**2))

    pos_flux = np.nansum(x[x > 0])
    neg_flux = np.nansum(x[x < 0])
    imb = (pos_flux + neg_flux) / (np.abs(pos_flux) + np.abs(neg_flux) + 1e-12)

    print(f"\n==== {name} ====")
    print(f"Mean Br      = {mean:8.3f} G")
    print(f"Std  Br      = {std:8.3f} G")
    print(f"RMS  Br      = {rms:8.3f} G")
    print(f"Total +flux  = {pos_flux:12.3e}")
    print(f"Total -flux  = {neg_flux:12.3e}")
    print(f"Flux imbalance = {imb:8.3f}  (越接近 0 越好)")


def quiet_sun_noise(br, lat_deg):
    """
    在“安静太阳区”估计噪声水平：
    - 排除强场像素 |Br| > STRONG_TH
    - 只取中低纬（例如 |lat| < 60°）
    """
    mask = np.isfinite(br)
    mask &= (np.abs(br) < STRONG_TH)
    mask &= (np.abs(lat_deg) < 60.0)

    x = br[mask]
    noise_std = np.nanstd(x)
    return noise_std


def compare_two_maps(ref, oth, name_pair="HMI vs MAP1"):
    """
    与参考图（ref）做逐像素对比：
    - 线性拟合 y = a x + b
    - 相关系数 r
    - 差值 RMS
    """
    mask = np.isfinite(ref) & np.isfinite(oth)
    x = ref[mask].ravel()
    y = oth[mask].ravel()

    sel = (np.abs(x) < BR_CLIP) & (np.abs(y) < BR_CLIP)
    x = x[sel]
    y = y[sel]

    x_mean = x.mean()
    y_mean = y.mean()
    cov = np.mean((x - x_mean) * (y - y_mean))
    var = np.mean((x - x_mean) ** 2)
    a = cov / (var + 1e-12)
    b = y_mean - a * x_mean

    r = cov / (np.std(x) * np.std(y) + 1e-12)

    diff = y - x
    rms_diff = np.sqrt(np.mean(diff ** 2))

    print(f"\n==== Pair: {name_pair} ====")
    print(f"Linear fit (oth vs ref): y = {a:.3f} * x + {b:.3f}")
    print(f"Correlation r           = {r:.3f}  (越接近 1 越好)")
    print(f"RMS difference          = {rms_diff:.3f} G  (越小越好)")

    return x, y, diff


def scatter_sample(x, y, title):
    """画 HMI vs 其它 图的散点 / hexbin 图"""
    N = x.size
    if N > 200_000:
        idx = np.random.choice(N, 200_000, replace=False)
        xs = x[idx]; ys = y[idx]
    else:
        xs, ys = x, y

    plt.figure(figsize=(5, 5))
    plt.hexbin(xs, ys, gridsize=120, bins='log')
    plt.xlabel("HMI Br (G)")
    plt.ylabel("Other Br (G)")
    plt.title(title)
    plt.axline((0, 0), slope=1, color='k', linestyle='--', linewidth=1)
    cb = plt.colorbar()
    cb.set_label("log N")
    plt.xlim(-BR_CLIP, BR_CLIP)
    plt.ylim(-BR_CLIP, BR_CLIP)
    plt.tight_layout()
    plt.show()


def lat_profile(br, lat2d):
    """按纬度求 <|Br|> 剖面（1° bin）"""
    mask = np.isfinite(br)
    lat_bins = np.arange(-90, 91, 1)
    prof = np.zeros_like(lat_bins, dtype=float)
    prof[:] = np.nan

    for i, lat0 in enumerate(lat_bins):
        m = mask & (lat2d >= lat0 - 0.5) & (lat2d < lat0 + 0.5)
        if np.any(m):
            prof[i] = np.nanmean(np.abs(br[m]))
    return lat_bins, prof


# ---------- 主流程 ----------

# 1. 读取三张 Br 图
br_hmi,  hdr_hmi  = load_br(fname_hmi)
br_map1, hdr_map1 = load_br(fname_map1)
br_map2, hdr_map2 = load_br(fname_map2)

print("Shapes:", br_hmi.shape, br_map1.shape, br_map2.shape)

# 2. 如果 HMI 分辨率与另外两张不一致，插值到 map1 的网格
if br_hmi.shape != br_map1.shape:
    if br_hmi.shape[1] == br_map1.shape[1]:
        print("[Regrid] HMI 分辨率与 2200_out / HSOC 不一致，开始在纬向插值到 "
              f"{br_map1.shape[0]}×{br_map1.shape[1]} 网格...")
        br_hmi = regrid_to_target_lat(br_hmi, hdr_hmi, hdr_map1, br_map1.shape)
        # 之后统一用 map1 的 WCS 作为“标准网格”
        hdr_hmi = hdr_map1
    else:
        raise RuntimeError("HMI 与其它图经向像素数也不同，目前脚本没处理这种情况。")

# 再检查一遍
assert br_hmi.shape == br_map1.shape == br_map2.shape, "重采样后尺寸仍不一致，请检查。"

# 3. 统一使用 map1 的 WCS 生成 lat / lon 网格
lat2d, lon2d = get_lat_lon(hdr_map1, br_map1.shape)
extent = [lon2d.min(), lon2d.max(), lat2d.min(), lat2d.max()]

# 4. 每张图的全局统计量
global_stats(br_hmi,  "HMI (regridded)")
global_stats(br_map1, "MAP1 (2200_out)")
global_stats(br_map2, "MAP2 (HSOC)")

# 5. 噪声估计（安静太阳区）
noise_hmi  = quiet_sun_noise(br_hmi,  lat2d)
noise_m1   = quiet_sun_noise(br_map1, lat2d)
noise_m2   = quiet_sun_noise(br_map2, lat2d)

print("\n==== Quiet-Sun noise (std in |lat|<60°, |Br|<%.1f G) ====" % STRONG_TH)
print(f"HMI : {noise_hmi:.3f} G")
print(f"MAP1: {noise_m1:.3f} G")
print(f"MAP2: {noise_m2:.3f} G")

# 6. 与 HMI 做逐像素对比（只用 x/y 做拟合和相关，diff 只用于数值，不再拿去画图）
x_m1, y_m1, _ = compare_two_maps(br_hmi, br_map1, "HMI vs MAP1 (2200_out)")
x_m2, y_m2, _ = compare_two_maps(br_hmi, br_map2, "HMI vs MAP2 (HSOC)")

# 7. 差值图（用 2D 差值：原始图直接相减）
diff_map1 = br_map1 - br_hmi     # MAP1 - HMI
diff_map2 = br_map2 - br_hmi     # MAP2 - HMI

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

im1 = axes[0].imshow(diff_map1, origin='lower', cmap='coolwarm',
                     vmin=-10, vmax=10, extent=extent, aspect='auto')
axes[0].set_title("MAP1 (2200_out) - HMI")
axes[0].set_ylabel("Latitude (deg)")
plt.colorbar(im1, ax=axes[0], label="ΔBr (G)")

im2 = axes[1].imshow(diff_map2, origin='lower', cmap='coolwarm',
                     vmin=-10, vmax=10, extent=extent, aspect='auto')
axes[1].set_title("MAP2 (HSOC) - HMI")
axes[1].set_xlabel("Carrington Longitude (deg)")
axes[1].set_ylabel("Latitude (deg)")
plt.colorbar(im2, ax=axes[1], label="ΔBr (G)")

plt.tight_layout()
plt.show()

# 8. 散点图（用扁平化后的 x_m*, y_m*）
scatter_sample(x_m1, y_m1, "HMI vs MAP1 (2200_out)")
scatter_sample(x_m2, y_m2, "HMI vs MAP2 (HSOC)")

# 9. 分纬度平均 |Br|
lat_bins, p_hmi  = lat_profile(br_hmi,  lat2d)
_,        p_m1   = lat_profile(br_map1, lat2d)
_,        p_m2   = lat_profile(br_map2, lat2d)

plt.figure(figsize=(6, 5))
plt.plot(lat_bins, p_hmi,  label="HMI")
plt.plot(lat_bins, p_m1,   label="MAP1 (2200_out)")
plt.plot(lat_bins, p_m2,   label="MAP2 (HSOC)")
plt.xlabel("Latitude (deg)")
plt.ylabel("<|Br|> (G)")
plt.title("Mean |Br| vs latitude")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
