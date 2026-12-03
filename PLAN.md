# 学术论文错误标题检测研究计划

## 研究问题与控制实验

所有主模型使用种子 42 和相同的分组训练、验证集。模型输入为机器提取的标题。遇到空白标题时，系统直接标记提取错误。矩阵共 15 个主配置、7 个单独控制配置，另有 4 次额外种子运行。

|问题|比较|研究依据|
|---|---|---|
|RQ1 词项统计|M0 多数类、M1 计数 NB、M2 词 TF-IDF NB、M5 词 TF-IDF SVM|M2 与 M5 词表和变换一致，可比较分类器|
|RQ2 字符线索|M2 词、M3 字符、M4 两者拼接，均为 NB|验证与正式测试的错误类召回、F1，配合格式扰动|
|RQ3 静态词向量|M6 均值、max、min、M7 均值加两种极值、multi_weighted、multi_format、M8 完整特征|同种子共享训练侧词向量，分别增减加权向量与格式块|
|RQ4 上下文及微调|M9 冻结 CLS、M10 冻结均值、M11 端到端 BERT|池化对比保持分类器类型相同；冻结与微调同时改变读出方式和训练目标|
|RQ5 科学领域预训练|M10 对 M12 冻结均值；M11 对 M13 端到端微调|控制架构和训练规模；另按两个词表的分词长度差异做描述性分层|
|RQ6 格式融合|format_only、M11、M14、M14-no-structure、M14-frozen|M14 与 M14-no-structure 使用相同宽度的分类头；M14 与 M14-frozen 比较是否更新编码器|
|RQ7 成本与错误类型|加载、特征、分类头用时及磁盘依赖；真实错例、模型分歧、固定规则扰动|官方错误与开发集扰动分别统计，保留逐条分数和对应分母|

M6 和 M8 使用 42、123、2026 三个种子。三次运行共享数据划分。开发侧另有 15 项计数 NB 小样本验证比较。模型选择使用验证 Macro-F1，记录错误类 F1 和召回；固定间隔阈值为 0。正式测试上的主要比较、区间和检验族在 [决策记录](docs/decisions.md) 指定。

## 阶段、依赖与产物

|阶段|依赖|执行与检查|主要产物|
|---|---|---|---|
|00 文献|课程原文、教师论文、固定版本参考代码|核对课程正类、参考特征拼接、层索引及基线评价|docs/assignment.md、literature_review.md、reference_audit.md|
|01 数据与环境|教师原件、官方模型发布版本|记录原件 SHA-256、物理行处置、分组与重叠；探测本机后端、分词长度和精度|data/splits、docs/data_audit.md、docs/environment.md、configs/*-revision.json|
|02 统计模型|训练和验证划分|手写 NB 与标准库比较；训练 M0–M5|runs/classic_*、results/metrics/nb_search.csv|
|03 静态语义|开发划分、词向量运行环境|训练 Word2Vec、池化和格式消融、三种子；验证 415 维特征|runs/classic_*、results/metrics/word2vec_audit.json|
|04 上下文模型|官方本地模型、实机基准|串行训练冻结与微调 BERT、SciBERT，保存最优权重和可恢复轮次|runs/M9 至 M13、logs/deep-*.log|
|05 融合与冻结|开发数据、相同精度和批次规则|运行三个 M14 配置；逐条核查验证指标、加载后复测；冻结全部配置和权重|runs/M14*、results/metrics/validation.csv、configs/frozen.json|
|06 正式测试与分析|完整冻结清单|统一预测所有官方记录，重算三种口径、配对分析、验证扰动、投影及人工错例|results/predictions、metrics、figures、embeddings、docs/case_review.md|
|07 交付|正式实验及六页应用|本地真实推理、浏览器交互、回归测试、检查图表与结论、汇总逐项证据|docs/experiment_report.md、presentation_guide.md、final_audit.md、final_delivery.md、acceptance.md|

运行进度以本机检查点、真实日志和 [进度记录](docs/progress.md) 为准。完整条款见 本地课程项目任务书 `docs/assignment.md`，从原件复现的操作见 [复现指南](docs/reproduction.md)。

## 24 GB Mac 上的运行安排

阶段 04、05 的大型训练及今后的重复微调均执行 [本机训练规范](AGENTS.md)。启动前确认上一项训练已退出，核对可复用缓存和检查点，限制 CPU 线程与工作进程。在当前模型、精度和序列长度下，依据真实训练标题的小批量递增基准选择可持续的批量。

从基准到作业退出，跟踪内存压力、全机 Swap、剩余磁盘、每秒处理标题数及可读取的 macOS 热状态。遇到持续黄/红内存压力、大量 Swap、OOM、严重降频或热告警时，优先保存可用检查点，降载或暂停队列。状态恢复后，核对检查点、用较低负荷短测并分段续训。全程保留 macOS 和 MPS 安全保护。

保留完整实验矩阵。实测表明重复微调超出本机可持续负荷时，优先推进其他实验，用基准、压力记录和剩余工作量评估学校高算的必要性。
