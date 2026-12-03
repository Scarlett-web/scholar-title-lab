# Scholar Title Lab

**基于多粒度文本表示与领域预训练语言模型的学术论文错误标题检测研究**

Detection of Wrongly Extracted Scholarly Titles via Multi-granularity Text Representations and Domain-specific Pre-trained Language Models

这个信息检索课程实验使用教师提供的标题，判断 CiteSeer 的机器提取是否出错。内部标签 1 表示错误标题，0 表示正确标题。所有模型只接收机器提取的原文。研究报告讨论哪些模型更能找出错误、为此误报了多少正确标题，以及这些收益花费多少计算成本。

## 在本机打开

在仓库根目录创建 Python 3.13 虚拟环境并安装依赖。完整演示需要按复现指南在本机准备教师数据、逐条预测、投影坐标、基础模型缓存和实验权重。

```sh
python3.13 -m venv .venv
mkdir -p cache/pip cache/tmp
PIP_CACHE_DIR="$PWD/cache/pip" TMPDIR="$PWD/cache/tmp" .venv/bin/python -m pip install -r requirements.txt
scripts/local.sh -m streamlit run app.py --server.port 8512
```

浏览器地址 [Scholar Title Lab](http://127.0.0.1:8512)。可浏览数据和误判、对照已训练模型、交互探索 t-SNE，以及输入标题进行离线推理。空白标题走统一判错规则。评分采用有界决策分数，原始间隔同时显示。

## 数据与设计

两个训练文件各 118,079 行。规范化去重、冲突和空文本处置后，分组得到训练 169,567 条、验证 42,392 条。官方 1,000 条全部可评估，包括 24 条空机器标题。194 条官方记录与保留开发数据的规范化文本或近重复签名重合，严格评估保留 806 条。训练和验证从未使用官方标注选参。[数据审计](docs/data_audit.md) · [研究计划](PLAN.md)

|课程任务|实验配置|
|---|---|
|A　朴素贝叶斯|M0 多数类，M1 手写计数 NB，M2/M3/M4 的词、字符及联合 TF-IDF NB，M5 同词特征线性 SVM|
|B　Word2Vec + SVM|M6 均值、M7 三池化、M8 加权和格式融合；极值、格式和加权控制；M6/M8 三种子|
|C　预训练语言模型|M9/M10 冻结 BERT 的 CLS/Mean + SVM，M11 端到端 BERT；M12/M13 对应 SciBERT；M14 及同宽分类头和冻结对照|
|D　展示与分析|统一测试和联合采样 t-SNE，微调前后第 1–12 层；多指标、配对统计、鲁棒性和逐条错误|

## 正式实验结果

全部 15 个主配置和 11 次控制或额外种子运行均已完成。对 1,000 条官方记录逐一预测，含 24 条空标题。按验证 Macro-F1 选择的主配置为 **M13**（验证 0.8446）。它在官方测试上找出 390 个错误标题，漏检 42 个，误报 81 个正确标题。

| 模型   |    准确率 |   错误类精确率 |   错误类召回率 |   错误类 F1 |   Macro-F1 |
|:-----|-------:|---------:|---------:|---------:|-----------:|
| M1   | 0.7580 |   0.7295 |   0.6991 |   0.7139 |     0.7521 |
| M4   | 0.7940 |   0.7678 |   0.7500 |   0.7588 |     0.7895 |
| M8   | 0.8030 |   0.7594 |   0.7963 |   0.7774 |     0.8004 |
| M9   | 0.8440 |   0.7863 |   0.8773 |   0.8293 |     0.8428 |
| M11  | 0.8770 |   0.8337 |   0.8935 |   0.8626 |     0.8756 |
| M12  | 0.8520 |   0.7983 |   0.8796 |   0.8370 |     0.8507 |
| M13  | 0.8770 |   0.8280 |   0.9028 |   0.8638 |     0.8758 |
| M14  | 0.8670 |   0.8147 |   0.8958 |   0.8534 |     0.8658 |

上表为种子 42、官方全流程口径。非空文本口径共 976 条，严格去除开发侧近重复后共 806 条。完整汇总见 [官方全量](results/metrics/official.csv)、[非空标题](results/metrics/nonempty.csv)、[严格口径](results/metrics/strict.csv) 和 [验证集](results/metrics/validation.csv)。详细数值、置信区间、错因分析和结论见 [实验报告](docs/experiment_report.md)。

## 项目入口

|路径|内容|
|---|---|
|[scholar_title](scholar_title)|数据划分、模型、统一评分、正式评估、统计与绘图|
|[scripts](scripts)、[tests](tests)|实验命令与自动化核查|
|[configs](configs)|基础模型版本、MPS 精度与冻结配置|
|[app.py](app.py)|Streamlit 网页源码|
|[汇总表](results/metrics)、[计时](results/logs)|正式指标、统计检验、多种子、鲁棒性和运行耗时|
|[实验图表](results/figures)、[t-SNE 图](results/embeddings)|已完成实验的静态图表|
|[交付清单](docs/final_delivery.md)|文档入口与本地复核资料|

教师原件、含标题的数据及逐条结果、模型工件、虚拟环境和第三方参考文件保存在本机。安装、单模型训练、断点恢复、批量实验和正式评估的命令见 [复现指南](docs/reproduction.md)。算法材料见 [答辩讲义](docs/presentation_guide.md)。
