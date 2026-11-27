# 磁力线生成：共同低阶场约束

主仓库是 `D:\pfss3`。现在使用根目录 `run_fieldlines.py`，默认运行用户选定六联图对应的 G4 路线。旧 `run`、`batch` 和 `products` 入口没有改变；不要把旧入口当成新路线。

## 直接运行

在仓库根目录运行：

```powershell
& 'D:\Miniconda3\envs\sunpy310\python.exe' .\run_fieldlines.py
```

默认依次计算 CR2200、CR2284 的 HMI、GONG、SMAT，共六组真实磁力线。输出进入 `runs/fieldlines_shared-loworder_<时间>/`，不会覆盖已有目录。也可以使用 `python -m pfss_pipeline.cli fieldlines`。可用 `--out <新目录>` 指定输出，`--no-render` 只跳过图片，仍生成 VTP；`--prepare-only` 只检查和生成模型边界。预处理完成后正式运行请另选空目录，不复用旧缓存。

## 输入与科学处理

默认配置：`pfss_pipeline/configs/shared_loworder_cr2200_cr2284.json`。输入快照在 `runs/fieldline_inputs/`，运行时不再访问原实验目录。该输入目录被仓库已有的 Git 忽略规则排除；给别人完整复现时必须同时提供这六个 FITS、候选选择记录和配置，不能只提供源码。

1. 读取同周期三源的规范 CEA 边界，360 纬度行、720 经度列，像素中心经度 0.25 至 359.75 度，纬度按 sin(latitude) 等间隔。严格核对 CR、来源、单位和坐标，不自动猜测翻转方向。
2. SMAT 使用之前冻结的 HMI 参考选择候选：CR2200 为 `construction_raw__s22.5_p2_mean`，CR2284 为 `construction__s7.5_p4_huber`。这不是从 daily full-disk 原始图重新拼接，也不会对新的 CR 自动套用这两个候选。
3. 对 SMAT 缺测处补值。在有效的 ±45°区域、固定经度训练块上，用正斜率 Huber 仿射拟合将 HMI、GONG 转到 SMAT 尺度，平均后只填缺测像素。这不是 ODR。原有效像素在补值阶段不变，全局磁通平衡随后会改变零点。
4. 在全球完整边界上提取实球谐 l=1、2、3 分量。三源均减去自身低阶分量，再加上 HMI 与 GONG 低阶系数的平均。离散投影的正交余项不变，最终再次去除全局均值。不增加高斯平滑，不截掉高纬。
5. pfsspy 1.2.0 求解：40 个径向网格、源表面 2.5 R_sun。使用经过审查的等价对数域径向核防止溢出，不修改安装目录；当前入口顺序求解，不支持同一进程内并发调用该径向核。
6. 固定 1200 个 Fibonacci 等面积种子，纬度 ±85°、半径 1.001 R_sun。步长 0.25，最大 12000 步。异常终止以同一场、同一种子用 PythonTracer 重试，atol/rtol 均为 1e-6，每条最多 6000 次场评估或 10 秒。未解决轨迹仍标记为 uncertain，不伪造延伸。
7. 导出实际磁力线和光球球面 VTP，再用固定相机的 PyVista/VTK 渲染，由 Matplotlib 合成六联图。

这条路线是**全局共同低阶约束**，不是仅替换 45°以外极区。更一致的高空结构部分由共同约束施加，不能声称三源独立观测自然一致。

## 输出

每个 `CRxxxx/HMI|GONG|SMAT/` 中：

- `input_boundary.fits`：输入副本，保留原数据和 SMAT 缺测。
- `model_boundary.fits`：经过共同约束的求解边界，不冒充独立观测数据。
- `field_lines.vtp`：所有可导出的实际轨迹，包括 uncertain。
- `field_lines_display.vtp`：排除 uncertain，图中对应的磁力线；ParaView 选择 cell data 的 `line_class`。
- `field_lines_seedlat45.vtp`：仅选种子起点在 ±45°内的可靠轨迹，整条保留；不是低纬裁剪边界外推。
- `photosphere_br.vtp`：实际模型边界 Br 球面，可与磁力线一起加载。
- `source_surface_br.fits`、`seeds_and_lines.csv`、`qc.json`：源表面场、逐种子追踪记录和质量检查。

输出根目录保存 `field_lines_comparison.png/pdf` 与 `manifest.json`，每个 CR 保存 `boundary_processing.json`，记录补值系数和约束前后球谐系数。磁力线单位为 R_sun，Carrington Cartesian 坐标，z 指北；line_class=+1 向外开放、-1 向内开放、0 闭合、2 不确定。

这是新的磁力线分支，不声称已经重跑旧正式产品链的三维 HDF5、PIL/多高度中性线或论文。今后若使用其诊断，必须从这里的模型边界/同次 PFSS 解重新计算，不能混用旧边界的诊断。

## 保留的对照

`run_fieldlines.py --mode independent` 采用相同输入、补值和追踪，但不共享低阶场，便于隔离共同约束的影响；它不是历史 G0 的逐字复现。历史独立流程仍使用原来的命令，旧结果没有移动或删除。

## 新周期与数据移植

新 CR 必须先产生同周期、同规范的三张输入图并更新配置。SMAT 可保留 NaN 缺测；HMI/GONG 必须完整。非规范网格会明确报错，应先做经度/纬度和面积重采样核查，而不能直接翻转到看起来相似。需要重新做 HMI 参考候选选择时，在上游完成并保存候选记录，再输入本入口；本模块不替代该选择过程。

一次性从旧实验导入输入使用 `python -m pfss_pipeline.import_fieldline_inputs --experiment <旧实验目录>`，不复制旧 VTP。算法本身不依赖该旧目录。对应数值内核提取自 `fieldline_comparison_20261017/run_comparison.py` 和其 `vendor/upstream_pfss.py`；只保留本路线必要函数。

## 本次整合验证（2026-10-22）

已从新入口重新求解并追踪六组数据，输出在 `runs/shared_loworder_cr2200_cr2284_20261022/`。对比原 G4 结果：六张边界、六张源表面场及六组 VTP 顶点坐标的最大差值均为 0，逐种子磁力线分类一致率均为 100%。这验证了算法迁移复现，不代表独立观测真实性或完整数值收敛证明。

每组完整 VTP 含 1200 条轨迹。可靠展示轨迹数按 CR2200 HMI/GONG/SMAT、CR2284 HMI/GONG/SMAT 顺序为 1196、1200、1200、1198、1199、1198，其余保留在完整文件中并标记 uncertain。核查记录位于输出目录的 `integration_verification.json`。新六联图已人工检查。

`python -m unittest tests.test_constrained_fieldlines -v` 的 10 项测试通过，包括共同系数、正交余项、缺测补值、CR/来源/坐标检查、固定种子、禁止覆盖、默认入口和求解器内核恢复。没有改写原始 PFSS3 产品算法，也未改动论文。
