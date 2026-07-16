import os
from sunpy.net import Fido
from sunpy.net import attrs as a

# 设置 JSOC 邮箱
os.environ["JSOC_EMAIL"] = "18031129860@163.com"  # 替换为你自己的邮箱

# 指定 Carrington 旋转号，例如 2144
crot_num = 2144

# 构建查询参数
time = a.Time('2013/11/21', '2013/11/21')  # 时间范围必须覆盖该周期（JSOC 查询需要）
series = a.jsoc.Series('hmi.synoptic_mr_polfil_720s')
crot = a.jsoc.PrimeKey('CAR_ROT', crot_num)
notify = a.jsoc.Notify(os.environ["JSOC_EMAIL"])

# 查询并下载数据
result = Fido.search(time, series, crot, notify)
files = Fido.fetch(result)

# 输出下载的文件路径
print("下载完成的文件：", files)
