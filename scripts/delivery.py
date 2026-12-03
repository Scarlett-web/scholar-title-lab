"""Publish the course delivery index after the independent and browser checks."""
import json
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd

from scholar_title.data import fingerprint

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"
MET = ROOT / "results/metrics"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def main():
    audit = read("logs/independent-final-check.json")
    browser = read("results/interactive/browser_checks.json")
    views = read("results/embeddings/manifest.json")["views"]
    validation_check = read("results/metrics/validation_inference_parity.json")
    suite = ElementTree.parse(ROOT / "logs/final-tests.xml").getroot().find("testsuite")
    if suite is None or any(int(suite.get(k,"0")) for k in ("errors","failures","skipped")):
        raise RuntimeError("The full test suite must run before publishing the delivery index")
    if audit["status"] != "verified" or browser["scope"] != "official" or len(views) != 44:
        raise ValueError("Formal evidence is incomplete")
    if len(validation_check["experiments"]) != 26:
        raise ValueError("Missing validation-to-deployment comparisons")
    for event in browser["checks"]:
        if not (ROOT / "results/interactive" / event["screenshot"]).is_file():
            raise FileNotFoundError(event["screenshot"])
    for doc in ("case_review.md", "experiment_report.md", "presentation_guide.md", "final_audit.md"):
        if not (DOC / doc).is_file():
            raise FileNotFoundError(doc)
    val = pd.read_csv(MET / "validation.csv")
    official = pd.read_csv(MET / "official.csv").set_index(["model_id", "seed"])
    main_ids = [f"M{i}" for i in range(15)]
    best = val[val.model_id.isin(main_ids) & val.seed.eq(42)].sort_values("macro_f1", ascending=False).iloc[0]
    selected = official.loc[(best.model_id, 42)]
    scopes = {name: int(pd.read_csv(MET / f"{name}.csv").n.iloc[0]) for name in ("official","nonempty","strict")}
    if scopes != dict(official=1000, nonempty=976, strict=806) or len(official) != 26:
        raise ValueError(f"Unexpected experimental coverage {scopes}")
    short_models = ["M1","M4","M8","M9","M11","M12","M13","M14"]
    core = official.xs(42,level="seed").loc[short_models,["accuracy","wrong_precision","wrong_recall","wrong_f1","macro_f1"]]
    core.columns = ["准确率","错误类精确率","错误类召回率","错误类 F1","Macro-F1"]
    core.index.name = "模型"
    summary = f"""## 正式实验结果

全部 15 个主配置和 11 次控制或额外种子运行均已完成。对 1,000 条官方记录逐一预测，含 24 条空标题。按验证 Macro-F1 选择的主配置为 **{best.model_id}**（验证 {best.macro_f1:.4f}）。它在官方测试上找出 {int(selected.tp)} 个错误标题，漏检 {int(selected.fn)} 个，误报 {int(selected.fp)} 个正确标题。

{core.to_markdown(floatfmt=".4f")}

上表为种子 42、官方全流程口径。非空文本口径共 976 条，严格去除开发侧近重复后共 806 条。详细数值、置信区间、错例和结论见 [实验报告](docs/experiment_report.md)。复核材料见 [17 项验收表](docs/acceptance.md) 和 [交付清单](docs/final_delivery.md)。

"""
    readme = ROOT / "README.md"
    text = readme.read_text()
    before, after = text.split("## 项目入口",1)
    previous = "## 正式实验结果" if "## 正式实验结果" in before else "## 实验状态"
    readme.write_text(before.split(previous,1)[0] + summary + "## 项目入口" + after,encoding="utf8")

    items = [
        ("教师 A、B、C、D", "M1–M14 的正式分类、两种 BERT 路线与真实输出可视化", "../results/metrics/official.csv"),
        ("数据与原件追溯", "原件 SHA-256、清洗处置及物理行身份已核验", "data_audit.md"),
        ("核心与主要实验", "15 个主配置和 11 次控制或额外种子运行均有实验身份与磁盘模型", "../configs/frozen.json"),
        ("领域模型对照", "冻结和微调 BERT/SciBERT 均已评估；分词长度分层另外报告", "experiment_report.md"),
        ("统一口径", "26 个实验分别覆盖全量 1000、非空 976、严格 806", "../logs/independent-final-check.json"),
        ("隔离与泄漏", "开发分组互斥，按验证选模，冻结哈希与三个集合均已核查", "final_audit.md"),
        ("词向量特征", "真实 415 维分类特征、加权块、OOV 与对照实验可核查", "../results/metrics/word2vec_audit.json"),
        ("Transformer 正确性", "两份真实权重、遮罩、12 层、池化、梯度及恢复测试通过", "../tests/test_deep.py"),
        ("消融、错例、图", "静态和深度控制模型、人工对读及真实投影", "case_review.md"),
        ("种子、扰动、融合和统计", "M6/M8 各三种子，配对区间、Holm 检验、七种扰动及融合对照", "experiment_report.md"),
        ("正式预测重算", "独立实现逐条对齐并复核 26 × 3 行汇总", "../logs/independent-final-check.json"),
        ("正式图表", f"真实预测和特征、{len(views)} 个投影视图，另有类别、指标、效率等图", "../results/embeddings/manifest.json"),
        ("本地交互", "Chrome 验证六页及真实输入，包括空白标题", "../results/interactive/browser_checks.json"),
        ("测试与修复", f"完整测试 {suite.get('tests')} 项通过", "../logs/final-tests.xml"),
        ("完整文档", "报告、复现、审计、讲义、README 及交付清单", "final_delivery.md"),
        ("可复现性", "锁定模型版本、依赖、划分和训练参数，核查每个模型加载后的验证预测", "reproduction.md"),
        ("限制披露", "文本归属不可辨、单库测试、近重复启发式、单深度种子及本机计时口径", "experiment_report.md"),
    ]
    table = "\n".join(f"|{i}|{condition}|{note}。[证据]({link})|" for i,(condition,note,link) in enumerate(items,1))
    (DOC/"acceptance.md").write_text(
        "# 最终验收\n\n逐项对应任务书第 24 节。错误类为 1，全部指标使用冻结模型。\n\n"
        "|编号|条件|已验证的范围与证据|\n|---:|---|---|\n"+table+"\n",encoding="utf8")
    (DOC/"final_delivery.md").write_text(f"""# 课程实验交付清单

核查时间 {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}。正式冻结清单 SHA-256 为 `{fingerprint(ROOT/"configs/frozen.json")}`。

|交付内容|可打开的入口|
|---|---|
|课程报告与算法讲解|[中文实验报告](experiment_report.md) · [答辩讲义](presentation_guide.md) · [人工案例](case_review.md)|
|原件、数据与参考材料|[数据审计](data_audit.md) · [原件和划分指纹](../data/splits/identity.json) · [文献](literature_review.md) · [参考代码核查](reference_audit.md)|
|15 主模型、26 次实验|[冻结配置与权重路径](../configs/frozen.json) · [验证结果](../results/metrics/validation.csv)|
|三种正式口径|[全量](../results/metrics/official.csv) · [非空](../results/metrics/nonempty.csv) · [严格](../results/metrics/strict.csv) · [逐条预测目录](../results/predictions)|
|统计与可视化|[配对检验](../results/metrics/paired.csv) · [多种子](../results/metrics/seeds.csv) · [鲁棒性](../results/metrics/robustness.csv) · [科研图](../results/figures) · [投影目录](../results/embeddings)|
|本地六页展示|[应用入口](../app.py) · [正式浏览器核查及截图索引](../results/interactive/browser_checks.json)|
|运行与审核|[运行说明](../README.md) · [复现指南](reproduction.md) · [三轮审查](final_audit.md) · [独立重算](../logs/independent-final-check.json) · [17 项对照](acceptance.md)|

所有模型权重和教师数据保存在本地。完整测试有 {suite.get('tests')} 项通过；原始失败尝试、恢复过程与修复证据可从 [进度记录](progress.md) 追溯。
""",encoding="utf8")


if __name__ == "__main__":
    main()
