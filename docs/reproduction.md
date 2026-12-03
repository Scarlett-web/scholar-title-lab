# 从原始标题复现实验

所有命令在项目根目录执行。若要进行独立的全流程复现，使用一个新目录复制代码、训练原件、测试工作簿和三个教师 PDF。正式运行的冻结清单与预测是历史证据；新运行应写到自己的目录。在新目录中保留 configs/*-revision.json 和 configs/precision-mps.json，configs/frozen.json 属于已完成运行的输出。

## 环境

本机 Python 3.13.18 / macOS 27.2.1 arm64，M5 10 CPU 核、10 GPU 核、24 GiB unified memory。需要能编译 C 扩展的 clang。venv、二进制模型、训练语料和缓存均放在项目内。首次安装与官方模型下载需要联网。下列命令的 python3.13 指向兼容的本地解释器。

```sh
mkdir -p cache/pip cache/tmp logs configs data/processed data/splits results/{metrics,predictions,figures,embeddings,interactive}
python3.13 -m venv .venv
PIP_CACHE_DIR="$PWD/cache/pip" TMPDIR="$PWD/cache/tmp" .venv/bin/pip install -r requirements.txt
scripts/local.sh -m scripts.environment
scripts/local.sh scripts/fix_gensim.py
scripts/local.sh scripts/download_models.py bert
scripts/local.sh scripts/download_models.py scibert
scripts/local.sh -m scholar_title.data
scripts/local.sh -m scripts.audit_data
```

本机从 macOS 已配置的本地代理访问官方 HF 站点。若终端和浏览器使用不同网络路径，可给下载命令提供本机已有的 HTTPS_PROXY。模型标识、revision、大小及 Git blob/LFS SHA-256 在 configs/*-revision.json。脚本只下载分词、配置、卡片与所需的单份模型权重。已验证的本地模型可离线训练。

Gensim 4.4.0 发布的 Cython 声明把 C BLAS 数值 -1 当异常返回值，对应源码生成的 C 路径会将这次点积返回为零。项目仅在 .venv 编译本地 word2vec_inner 内核，移除两处错误的哨兵检查，保留该版生成的 C 接口。实际构建证据见 logs/gensim-build-release.log。最初尝试从 pyx 重新生成扩展时与随包的 companion extension ABI 不匹配，已改为使用发布版生成的 C，使 ABI 保持一致。

## 数据与开发

raw/positive_trainingSet、raw/negative_trainingSet、raw/testSet-1000.xlsx 是只读原件，references/ 下三个教师 PDF 也有 SHA-256。data/splits/identity.json 保存划分版本、种子、哈希；manifest.jsonl 记录每个物理行的处置。训练代码只读取 data/processed/train.jsonl 和 validation.jsonl，输入字段只取 title。原始来源、来源 ID、人工参照标题、标签等从未进入分类器。审核文件和指标均是本地文件。

```sh
DEEP_PRETRAINED_SMOKE=1 scripts/local.sh -m pytest -q tests/test_deep.py
scripts/local.sh -m pytest -q tests/test_classic.py
scripts/local.sh -m scripts.search_nb --wrong-label 1
scripts/local.sh -m scholar_title.deep M11 --benchmark --batch 32 --length 48
scripts/local.sh -m scripts.classic_train --models M1 --seeds 42
scripts/local.sh -m scripts.classic_train --models M6 M7 M8 max min multi_weighted multi_format format_only --seeds 42
scripts/local.sh -m scholar_title.deep M11 --batch 32 --length 48 --epochs 3 --resume
scripts/local.sh -m scripts.pipeline train
```

批量入口跳过已完成配置。单个深度训练的 --resume 从最近完整 epoch 恢复模型、优化器与学习率调度器，每个 epoch 重新设置确定的训练种子并重建批次顺序。若在一轮中途退出，该轮从头运行。硬件、库版本、设备调度可能影响末位数值。本机使用 caffeinate -i 维持训练期间空闲唤醒，未修改系统设置。训练资源采样可用 scripts/local.sh -m scripts.resource_watch。

词向量由对应训练集拟合，100 维、skip-gram、window=5、10 轮、单 worker。冻结编码器特征缓存名字包括模型文件组合指纹、划分文件哈希、最大长度及池化版本。M9/M10 复用一份带两个池化字段的缓存。词表、权重、模型宽度、标准化和头在各实验权重内，换划分应使用新运行目录，避免混用。

## 冻结、正式评测与重算

```sh
scripts/local.sh -m scripts.pipeline finalize
scripts/local.sh -m scholar_title.official recompute
scripts/local.sh -m scholar_title.analysis --wrong-label 1
scripts/local.sh -m scholar_title.figures
scripts/local.sh -m scripts.plot_costs
scripts/local.sh -m scholar_title.embeddings --official results/metrics/official.csv --test data/processed/test.jsonl
scripts/local.sh -m scripts.report
DEEP_PRETRAINED_SMOKE=1 scripts/local.sh -m pytest -q
scripts/local.sh -m streamlit run app.py --server.port 8512
```

finalize 需要完整预注册矩阵。冻结命令记录模型、配置、数据、推理代码及权重摘要。正式预测从冻结工件计算，包含所有原始测试行。official.csv、nonempty.csv、strict.csv 是三个独立分母，后两表的 coverage 仍相对 1,000 条。原始间隔及有界错误标题分数保存在 results/predictions。recompute 从已存预测验证原 ID 和数据并重算三份表，不调用模型。

采样图只用于解释。二维坐标、样本 ID、算法版本和参数位于 results/embeddings。两类别颜色统一；official 测试的输入特征不会用这些二维坐标拟合。实验报告从实验文件重新生成，人工案例评论在 docs/case_review.md 中另存。浏览器验证脚本在本机使用已有 Google Chrome 及 Playwright。项目不依赖在线推理或外部 API。

## 中断后的接续

`scripts/local.sh -m scripts.status` 同时读取进程与检查点，可区分正在训练、可恢复与已完成。当前 Mac 使用的独立队列监控命令为 `SCREENDIR="$PWD/cache/screen" screen -dmS scholar-queue scripts/local.sh -u -m scripts.finish_when_trained`，socket 目录应先用 `mkdir -p -m 700 cache/screen` 创建。监控先等待同一项目的已有进程结束；如报告仍待生成，从已保存轮次接续原配置，再提交冻结和正式评测。训练资源记录在 logs/training-resources.csv。

完成投影和浏览器验收后，运行 `scripts/verify_results.sh` 可重新计算三张正式表并执行包含真实预训练权重的完整测试，JUnit 结果保存在 logs/final-tests.xml。另运行 `scripts/local.sh -m scripts.independent_check` 可直接从原工作簿、冻结清单和逐条预测独立核对正式指标。整理人工案例与审查后，再运行 `scripts/local.sh -m scripts.report` 和 `scripts/local.sh -m scripts.delivery` 更新课程报告与交付索引。
