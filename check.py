from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt

fname = r'2200_out\out.fits'   # 你的 HMI/GONG 综合图
data = fits.getdata(fname).astype(float)

nlat, nlon = data.shape

# 看最左列和最右列整体差异
col0  = data[:, 0]
colL  = data[:, -1]

print("mean(col0) =", np.nanmean(col0))
print("mean(colL) =", np.nanmean(colL))
print("mean |col0-colL| =", np.nanmean(np.abs(col0 - colL)))

# 简单画一下原始 2D 图像
plt.figure(figsize=(10,4))
plt.imshow(data, origin="upper", aspect="auto", cmap="RdBu_r",
           vmin=-25, vmax=25)
plt.colorbar(label="Br (G)")
plt.title("Original synoptic map")
plt.show()
