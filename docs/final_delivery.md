# 课程实验交付清单

核查时间 2026-11-29 01:48 CST。正式冻结清单 SHA-256 为 `6c1dd9ecaa19f8edd4ba29ca3705e794d42d8096581ee69a02ef3a18b572b8dc`。

|交付内容|可打开的入口|
|---|---|
|课程报告与算法讲解|[中文实验报告](experiment_report.md) · [答辩讲义](presentation_guide.md)|
|原件、数据与参考材料|[数据审计](data_audit.md) · [文献](literature_review.md) · [参考代码核查](reference_audit.md)|
|15 主模型、26 次实验|[冻结配置与权重路径](../configs/frozen.json) · [验证结果](../results/metrics/validation.csv)|
|三种正式口径|[全量](../results/metrics/official.csv) · [非空](../results/metrics/nonempty.csv) · [严格](../results/metrics/strict.csv)|
|统计与可视化|[配对检验](../results/metrics/paired.csv) · [多种子](../results/metrics/seeds.csv) · [鲁棒性](../results/metrics/robustness.csv) · [科研图](../results/figures) · [静态投影图](../results/embeddings)|
|本地六页展示|[应用入口](../app.py)|
|运行与审核|[运行说明](../README.md) · [复现指南](reproduction.md) · [三轮审查](final_audit.md) · [17 项对照](acceptance.md)|

教师原件、实验权重、划分清单、逐条预测、人工错例、投影坐标与交互截图在本地复核。完整测试有 61 项通过；原始失败尝试、恢复过程与修复证据可从 [进度记录](progress.md) 追溯。
