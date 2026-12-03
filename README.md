# AVIRIS NetCDF to ENVI

Convert hyperspectral NetCDF-4 products to ENVI DAT/HDR with a Windows desktop app or CLI.

## Windows x64

Download the [portable ZIP](https://github.com/GeesinLi/aviris-nc-to-envi-legacy/releases/latest/download/AVIRIS-ENVI-Windows-x64.zip) and its [SHA256 checksum](https://github.com/GeesinLi/aviris-nc-to-envi-legacy/releases/latest/download/SHA256SUMS.txt). Extract the entire archive and run `AVIRIS-ENVI.exe` inside the `AVIRIS-ENVI` folder. Keep `_internal` and the other files alongside the executable. Direct conversion requires neither Python nor ENVI. QUAC requires a local license for the ENVI Atmospheric Correction Module.

## 打开与转换

1. 选择 NetCDF-4（HDF5）影像和输出目录。状态栏显示识别到的传感器、输入类型、数据变量及尺寸。
2. 输入类型和大气校正均可手动选择。自动模式对辐亮度使用 QUAC，对地表反射率直接导出。辐亮度也可手动直接输出。
3. “空间输出”提供正射和原始 H×W。自动模式使用已有投影网格或源产品的 GLT。正射模式要求存在可验证的投影或 GLT。原始 H×W 模式保留源行列布局，已有明确投影的影像仍保留投影。原始弯曲扫描仅在 HDR 中记录源地理信息，不会给它伪造规则地理网格。
4. 转换后用 ENVI 5.6 打开 DAT。HDR 与 DAT 一起移动。

AVIRIS-3 的有符号 GLT 采用原产品的一基索引规则和最近邻补值。EMIT 使用 location/glt_x 和 location/glt_y。两者都按源 GeoTransform 或明确提供的像元中心坐标写出。支持正北 UTM、WGS 84 经纬度、具有可解析 WKT 的部分通用投影，以及可表达的方形像元旋转。无法安全表达的剪切、翻转或不规则网格会被拒绝，原始 H×W 可用于保留数据本身。

## 波段处理

默认写 BBL，物理剔除默认关闭。可分别勾选剔除坏或废弃波段、剔除全空或全零波段，也可输入原始的 1 基波段号，例如 12, 130-141。最低有效率可剔除大量 NoData 的波段。正射模式只用 GLT 覆盖内的像元作为有效率分母。

质量依据包括源 BBL、显式好坏掩膜、有索引基准的坏波段清单，以及明确含义的状态和 CF 枚举。只有 AVIRIS-3 缺少可用质量标记时才按原项目的两个水汽吸收区间估计 BBL。剔除后，输出的波长、FWHM、波段名、BBL、默认显示波段及适用的光谱辅助向量随之更新，原始波段号与剔除原因写入 HDR。多个波段仍共享原来的空间网格与标签坐标。

## HDR 元数据

- 支持的 ENVI 关键字写入标准字段，包括维度、字节序、投影、数据类型、比例、NoData、波长、FWHM、BBL、波段名、默认 RGB、采集时间以及可解析的太阳角度和部分光谱字段。
- NC 根、组和变量的属性、维度标签、数据类型、轴对象路径及小型一维源变量保存在 HDR 的 nc 自定义字段。含控制字符、结构或不适合 ENVI 列表的值用编号的 Base64 JSON 段保存。解码方法为按编号拼接字段内容，再做 Base64 和 JSON 解码。
- 主影像写入 DAT。GLT、逐像元经纬度和其他大型辅助栅格的路径、形状与元数据仍可在 HDR 中追溯，辅助数组的全部像元仍由原 NC 保存。结构过大的向量同样以源路径记录。
- 无法用于标准字段的源 FWHM 保存于自定义字段。CF 填充值、有效范围、scale_factor 和 add_offset 会按源存储域处理。QUAC 写出 ENVI 的 uint16 结果，比例因子为 10000。

## 使用源码

[下载源码 ZIP](https://github.com/GeesinLi/aviris-nc-to-envi-legacy/archive/refs/heads/main.zip)

Windows x64，Python 3.10 至 3.13，含 Tkinter。推荐 python.org 的 Python。

    python -m pip install -r requirements.txt
    python app.py
    python -B -m unittest -v test_converter

命令行支持同一套转换功能。

    python app.py scene.nc --inspect
    python app.py scene.nc --output converted --grid ort --correction auto --report
    python app.py scene.nc --output native --grid native --drop-bad --drop-empty --remove-bands 12,37-40

构建只产出一个应用文件夹，自动带上可再发行的运行库说明。

    python -m pip install -r requirements-build.txt
    powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1 -Python python

## 核验与支持范围

使用发布版 EXE（隔离开发环境 PATH）重跑真实第六景。QUAC 正射输出为 1570 × 1493 × 284，DAT 与上一版逐字节相同。选原始 H×W 并物理去除坏/空波段时为 1280 × 1234 × 249，抽查的波段值与源 NC 一致。两个 HDR 都记录了 111 项源属性。本机 ENVI 5.6 分别打开两种输出并读取了相同的像元值，正射输出的投影与窗口坐标也通过复核。中文路径、文件损坏、同名输出和启动界面均已测。

AVIRIS-3 是真实数据重点验证路径。源码测试还覆盖了按官方结构构造的 EMIT 反射率、通用 CF 波段与变量识别、UTM 旋转、坏/空波段对齐、原始 H×W、拒绝伪造正射和拒绝覆盖已有结果。支持范围限于可判定数据变量、波长和轴顺序的 NetCDF-4 产品。未知布局、NC3、已有 DAT/HDR 转换及 FLAASH 输入准备不在当前应用范围。

- [AVIRIS-3 L1B 数据说明](https://doi.org/10.3334/ORNLDAAC/2356)
- [NASA EMIT 官方 GLT 处理代码](https://github.com/nasa/EMIT-Data-Resources/blob/main/python/modules/emit_tools.py)
- [ENVI 标准头字段](https://www.nv5geospatialsoftware.com/docs/ENVIHeaderFiles.html)
- [ENVI QUAC](https://www.nv5geospatialsoftware.com/docs/ENVIQUACTask.html)

