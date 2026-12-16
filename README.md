# AVIRIS NC → ENVI & ENVI / TIFF → MAT

两个独立的 Windows x64 桌面工具。解压整个程序文件夹，保留 _internal 和 licenses。双击对应 EXE 启动。旧版发行包可能仅含 NC 工具，当前源码可分别构建两个程序。

## ENVI-to-MAT

1. 选择 ENVI 影像（DAT、IMG、BSQ、BIL、BIP 等，旁边需有同名 HDR）或多波段 TIFF。选择 HDR 时程序尝试匹配数据文件。支持实数波段。
2. 可选标签支持单波段分类栅格、PNG、含 map 的 MAT v5/v7、ENVI 像素 ROI XML。留空生成同尺寸全零 map。应优先使用单通道类别编号图。8 位 RGB/RGBA 分类图按颜色整数升序编码，黑色与透明像元为背景，最多 256 个非黑颜色。分类图如有损压缩或抗锯齿，请先转类别编号图。
3. 确认影像与标签已经对齐。程序校验行列数，双方都有坐标系时还会核对坐标系、四角位置（容差 0.01 像元）。无坐标文件按原始行列使用，不自动重采样。
4. 选择保存位置。程序新建影像同名子目录，输出 MAT v5，只有 data（H×W×B，float32）与 map（H×W，uint8 或 uint16）。附带 inventory.json 保存原始波段号、可用波长、剔除原因、行范围与类别。已有标签时另写标签.txt。使用空目录避免同名文件冲突。
5. 默认去除 BBL=0、空、全零、常量及近似 −0.01 的占位波段。有效样本范围须整体落入 −0.01 ± 0.000001 才标记这种占位。可选择保留全部波段。无效像元填 0，保留有效负值，使用声明的缩放和偏移，不执行逐像元归一化或大气校正。无比例元数据时保留数值尺度。ENVI 裁剪后遗留的过长自定义波段号向量优先由波段名与波长交叉恢复，失败时明确记录局部编号。
6. 单变量超过 1,990,000,000 字节时自动沿行分块，所有分块共用同一波段选择。按编号沿第一维拼接，切块的标签与 data 同步。转换时需为临时文件和结果留出约两倍未压缩数据空间。

    python -m pip install -r requirements-mat.txt
    python envi_to_mat.py
    python envi_to_mat.py scene.dat out/scene.mat
    python envi_to_mat.py scene.tif tagged/scene.mat --labels classes.tif

## AVIRIS-ENVI

已完成大气校正的 L2A RFL_ORT 产品使用自动模式直出。只有辐亮度转反射率需要本机授权的 ENVI QUAC。保持原始波段时，在 ENVI 的 Spectral Subset 中选 Apply Bad Bands List。若需要导入其他软件，勾选两项剔除直接输出清理后的 DAT。无任何坏波段时无需再应用 BBL。原始 NC 请另行保留。


## 打开与转换

1. 选择 NetCDF-4（HDF5）影像和输出目录。状态栏显示识别到的传感器、输入类型、数据变量及尺寸。
2. 输入类型和大气校正均可手动选择。自动模式对辐亮度使用 QUAC，对地表反射率直接导出。辐亮度也可手动直接输出。
3. “空间输出”提供正射和原始 H×W。自动模式使用已有投影网格或源产品的 GLT。正射模式要求存在可验证的投影或 GLT。原始 H×W 模式保留源行列布局，已有明确投影的影像仍保留投影。原始弯曲扫描仅在 HDR 中记录源地理信息，不会给它伪造规则地理网格。
4. 转换后用 ENVI 5.6 打开 DAT。HDR 与 DAT 一起移动。

AVIRIS-3 的有符号 GLT 采用原产品的一基索引规则和最近邻补值。EMIT 使用 location/glt_x 和 location/glt_y。两者都按源 GeoTransform 或明确提供的像元中心坐标写出。支持正北 UTM、WGS 84 经纬度、具有可解析 WKT 的部分通用投影，以及可表达的方形像元旋转。无法安全表达的剪切、翻转或不规则网格会被拒绝，原始 H×W 可用于保留数据本身。

## 波段处理

默认写 BBL，物理剔除默认关闭。可分别勾选剔除坏或废弃波段、剔除全空或全零波段，也可输入原始的 1 基波段号，例如 12, 130-141。最低有效率可剔除大量 NoData 的波段。正射模式只用 GLT 覆盖内的像元作为有效率分母。

逐波段排除 NoData 后检查全零、恒定值与反射率占位值（同 MAT 检测规则）。HDR 记录原始属性名、分块和压缩信息。质量依据包括源 BBL、显式好坏掩膜、有索引基准的坏波段清单，以及明确含义的状态和 CF 枚举。只有 AVIRIS-3 缺少可用质量标记时才按原项目的两个水汽吸收区间估计 BBL。剔除后，输出的波长、FWHM、波段名、BBL、默认显示波段及适用的光谱辅助向量随之更新，原始波段号与剔除原因写入 HDR。多个波段仍共享原来的空间网格与标签坐标。

## HDR 元数据

- 支持的 ENVI 关键字写入标准字段，包括维度、字节序、投影、数据类型、比例、NoData、波长、FWHM、BBL、波段名、默认 RGB、采集时间以及可解析的太阳角度和部分光谱字段。
- NC 根、组和变量的属性、维度标签、数据类型、轴对象路径及小型一维源变量保存在 HDR 的 nc 自定义字段。含控制字符、结构或不适合 ENVI 列表的值用编号的 Base64 JSON 段保存。解码方法为按编号拼接字段内容，再做 Base64 和 JSON 解码。
- 主影像写入 DAT。GLT、逐像元经纬度和其他大型辅助栅格的路径、形状与元数据仍可在 HDR 中追溯，辅助数组的全部像元仍由原 NC 保存。结构过大的向量同样以源路径记录。
- 无法用于标准字段的源 FWHM 保存于自定义字段。CF 填充值、有效范围、scale_factor 和 add_offset 会按源存储域处理。QUAC 写出 ENVI 的 uint16 结果，比例因子为 10000。

## 使用源码

Windows x64，Python 3.10 至 3.13，含 Tkinter。推荐 python.org 的 Python。

    python -m pip install -r requirements.txt
    python app.py
    python -B -m unittest -v test_converter

命令行支持同一套转换功能。

    python app.py scene.nc --inspect
    python app.py scene.nc --output converted --grid ort --correction auto --report
    python app.py scene.nc --output native --grid native --drop-bad --drop-empty --remove-bands 12,37-40

每个构建命令产出一个独立应用目录，自带运行库说明。

    python -m pip install -r requirements-build.txt
    powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1 -Python python

    python -m pip install -r requirements-mat.txt
    powershell -NoProfile -ExecutionPolicy Bypass -File build_envi_mat.ps1 -Python python
    python -m unittest -v test_converter test_mat

使用 -Destination 可指定构建输出根目录。请勿在构建目录中放置用户数据。MAT 版需要 Tkinter、Rasterio、NumPy、SciPy 与 Pillow。

[ENVI spectral subset](https://www.nv5geospatialsoftware.com/docs/Subsetting.html) · [ENVI header](https://www.nv5geospatialsoftware.com/docs/ENVIHeaderFiles.html)