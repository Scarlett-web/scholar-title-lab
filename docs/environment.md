# 本机环境

macOS-27.2.1-arm64-arm-64bit-Mach-O，Python 3.13.18，PyTorch 2.15.0。

|项目|系统探测结果|
|---|---|
|CPU|Apple M5，10 个物理核|
|GPU|Apple M5（10 核）|
|内存|24 GiB|
|加速后端|MPS=True，CUDA=False|
|项目盘可用空间|764.1 GiB|

在项目根目录运行 `scripts/local.sh -m scripts.environment` 可重新检测。训练基准见 M11 基准（本地复核） 和 [训练精度对照](../configs/precision-mps.json)。
