"""Generate the Chinese report and defense summary from the frozen experiment matrix."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

MET = Path("results/metrics")
DOC = Path("docs")
MODEL_NAMES = {
    "M0": "多数类", "M1": "词项计数 NB", "M2": "词 TF-IDF NB", "M3": "字符 TF-IDF NB",
    "M4": "词与字符 NB", "M5": "词 TF-IDF SVM", "M6": "Word2Vec 均值",
    "M7": "Word2Vec 三池化", "M8": "Word2Vec 完整特征", "M9": "冻结 BERT CLS",
    "M10": "冻结 BERT 均值", "M11": "微调 BERT", "M12": "冻结 SciBERT 均值",
    "M13": "微调 SciBERT", "M14": "微调 BERT 与格式特征",
}
EFFECTS = [
    ("词换为字符", "M2", "M3"), ("词加入字符", "M2", "M4"),
    ("同词特征换分类器", "M2", "M5"), ("均值换为最大池化", "M6", "max"),
    ("均值换为最小池化", "M6", "min"), ("均值加入最大和最小池化", "M6", "M7"),
    ("三池化加入加权块", "M7", "multi_weighted"), ("三池化加入格式块", "M7", "multi_format"),
    ("加权特征加入格式", "multi_weighted", "M8"), ("格式特征加入加权", "multi_format", "M8"),
    ("冻结 BERT 改用均值", "M9", "M10"), ("冻结 CLS 流程换为微调", "M9", "M11"),
    ("相同冻结均值方案换领域模型", "M10", "M12"), ("相同微调方案换领域模型", "M11", "M13"),
    ("同一 MLP 加入格式输入", "M14-no-structure", "M14"), ("融合模型解冻编码器", "M14-frozen", "M14"),
]
COLUMNS = {
    "model_id": "配置", "accuracy": "准确率", "wrong_precision": "错误精确率",
    "wrong_recall": "错误召回", "wrong_f1": "错误 F1", "correct_f1": "正确 F1",
    "macro_f1": "Macro-F1", "roc_auc": "ROC-AUC", "average_precision": "AP",
    "fn": "漏检数", "fp": "误报数", "left_model": "A", "right_model": "B",
    "left_only_correct": "仅 A 正确", "right_only_correct": "仅 B 正确",
    "delta_wrong_f1": "错误 F1 差", "delta_lo95": "区间下界", "delta_hi95": "区间上界",
    "mcnemar_p": "原始 p", "holm_p": "Holm p", "n_train": "训练条数", "n": "评估条数",
    "seed": "种子", "train_seconds": "训练（秒）", "feature_seconds": "推理特征（秒）",
    "head_seconds": "分类头（秒）", "load_seconds": "加载（秒）", "infer_seconds": "全程推理（秒）",
    "throughput": "吞吐（条/秒）", "cohort": "分词长度分组", "wrong": "实际错误数",
    "n_changed": "有改动", "flips": "翻转数", "flip_rate_changed": "翻转率",
    "perturbation": "扰动", "label_assumption": "改动后标签",
    "baseline_wrong_f1": "原错误 F1", "perturbed_wrong_f1": "改动后 F1",
    "mean": "三种子均值", "sample_sd": "样本标准差",
}


def load_metric(name):
    return pd.read_csv(MET / f"{name}.csv")


def table(frame, columns=None):
    """Keep counts integral, tiny p-values visible and unavailable metrics distinct from zero."""
    data = frame.loc[:, columns].copy() if columns is not None else frame.copy()
    for col in ("mcnemar_p", "holm_p"):
        if col in data:
            data[col] = data[col].map(lambda val: f"{val:.3g}")
    for col in data.select_dtypes(include="float"):
        data[col] = data[col].map(lambda val: "—" if pd.isna(val) else f"{val:.4f}")
    return data.rename(columns=COLUMNS).to_markdown(index=False, disable_numparse=True)


def update_guide(paragraph):
    guide = DOC / "presentation_guide.md"
    text = guide.read_text(encoding="utf-8")
    start, end = "<!-- official-results-start -->", "<!-- official-results-end -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) > text.index(end):
        raise ValueError("Official results section missing or ambiguous in the defense guide")
    before, after = text.split(start)
    after = after.split(end)[1]
    guide.write_text(f"{before}{start}\n{paragraph}\n{end}{after}", encoding="utf-8")


def case_section():
    review = DOC / "case_review.md"
    if review.exists() and review.read_text(encoding="utf-8").strip():
        body = review.read_text(encoding="utf-8").strip()
        lines = body.splitlines()
        if lines[0].startswith("# "):
            lines = lines[1:]
        # Preserve the hierarchy of the standalone document under report section 12.
        return "\n".join("#" + line if line.startswith("#") else line for line in lines).strip()
    return ("人工逐例复核尚待完成。已有的漏检、误报、共同错误和双向分歧均可按原始 ID "
            "在[逐条案例清单](../results/metrics/cases.csv)中复查。")


def local_neighborhoods(manifest):
    """Describe colors in the rendered maps, without using them to fit a projection."""
    rows = []
    for model in ("M2", "M6", "M8", "M9", "M11", "M13", "M14"):
        view = manifest["views"][f"{model}_test"]
        points = pd.read_csv(Path("results/embeddings") / view["csv"])
        if points.id.tolist() != manifest["test_ids"]:
            raise ValueError(f"Projection sample differs from common IDs for {model}")
        coordinates = points[["x", "y"]].to_numpy()
        labels = points.label.to_numpy()
        dist = cdist(coordinates, coordinates, metric="sqeuclidean")
        np.fill_diagonal(dist, np.inf)
        # Stable ID order resolves any exact distance ties in a map.
        neighbors = np.argsort(dist, axis=1, kind="stable")[:, :10]
        concordance = np.mean(labels[neighbors] == labels[:, None], axis=1)
        rows.append((model, concordance[labels == 0].mean(), concordance[labels == 1].mean()))
    return pd.DataFrame(rows, columns=["配置", "正确标题的同类近邻比例", "错误标题的同类近邻比例"])


def main():
    freeze = json.loads(Path("configs/frozen.json").read_text())
    official, nonempty, strict = map(load_metric, ("official", "nonempty", "strict"))
    validation = load_metric("validation")
    expected = set(freeze["experiments"])
    for frame in (official, nonempty, strict, validation):
        if frame.experiment_id.duplicated().any() or set(frame.experiment_id) != expected:
            raise ValueError("Run IDs in report inputs differ from the frozen matrix")

    summary = official[official.seed.eq(42)].set_index("model_id", drop=False)
    primary = summary.loc[list(MODEL_NAMES)].copy()
    primary["模型"] = primary.model_id.map(MODEL_NAMES)
    dev = validation[validation.seed.eq(42)].set_index("model_id").loc[list(MODEL_NAMES)]
    # All comparisons below use seed 42. A test ranking never chooses a deployed checkpoint.
    focus = primary.loc[dev.macro_f1.idxmax()]
    raw = json.loads((MET / "data_audit.json").read_text())
    test = raw["splits"]["test"]
    total = test["n"] - test["missing_labels"]
    n_wrong = test["by_label"]["1"]
    n_correct = test["by_label"]["0"]
    n_text = int(nonempty.n.iloc[0])
    n_strict = int(strict.n.iloc[0])
    if not all(frame.n.eq(n).all() for frame, n in [(official, total), (nonempty, n_text), (strict, n_strict)]):
        raise ValueError("Inconsistent evaluation denominators within a reporting scope")

    def delta(a, b, metric="wrong_f1"):
        return f"{100 * (summary.loc[b, metric] - summary.loc[a, metric]):+.2f}"

    effects = pd.DataFrame([
        (name, a, b, delta(a, b), delta(a, b, "macro_f1"), delta(a, b, "wrong_recall"))
        for name, a, b in EFFECTS
    ], columns=["比较", "A", "B", "Δ错误 F1", "ΔMacro-F1", "Δ错误召回"])
    scopes = primary[["model_id", "wrong_f1", "fn", "fp"]].copy()
    for frame, label in ((nonempty, "非空错误 F1"), (strict, "严格错误 F1")):
        scopes[label] = frame[frame.seed.eq(42)].set_index("model_id").wrong_f1

    paired = load_metric("paired").query("family == 'primary'").copy()
    if not paired.status.eq("computed").all() or not paired.n_common.eq(total).all():
        raise ValueError("Primary paired comparisons are incomplete or cover different records")
    paired_cols = ["left_model", "right_model", "left_only_correct", "right_only_correct",
                   "delta_wrong_f1", "delta_lo95", "delta_hi95", "mcnemar_p", "holm_p"]
    interval = load_metric("intervals").set_index("experiment_id").loc[focus.experiment_id]
    seed_runs = official[official.model_id.isin(["M6", "M8"])].sort_values(["model_id", "seed"])
    seed_stats = load_metric("seeds").query("n_seeds > 1 and metric == 'wrong_f1'")
    robust = load_metric("robustness").query("experiment_id == @focus.experiment_id").copy()
    robust["label_assumption"] = robust.label_assumption.map({"preserved": "按原标签", "uncertain": "待重标"})
    robust["perturbation"] = robust.perturbation.replace({
        "surround_spaces": "首尾空格", "internal_linebreak": "单处断行", "nfc": "Unicode NFC",
        "casefold": "统一大小写", "append_punctuation": "追加省略号", "ocr_first_confusable": "一处 OCR 混淆",
        "drop_final_third_tokens": "去尾部约三分之一词",
    })
    robust_cols = ["perturbation", "label_assumption", "n_changed", "flips", "flip_rate_changed",
                   "baseline_wrong_f1", "perturbed_wrong_f1"]
    domain = load_metric("domain_cohorts").query("model_id in ['M11','M13']").copy()
    domain["cohort"] = domain.cohort.map({"scibert_shorter": "SciBERT 较短",
                                           "bert_shorter": "BERT 较短", "equal": "两者等长"})
    curve = load_metric("nb_search")
    trial = curve.loc[curve.macro_f1.idxmax()]
    wv = json.loads((MET / "word2vec_audit.json").read_text())
    precision = json.loads(Path("configs/precision-mps.json").read_text())
    manifest = json.loads(Path("results/embeddings/manifest.json").read_text())
    neighborhoods = local_neighborhoods(manifest)
    costs = primary.copy()
    costs["加载器依赖 MiB"] = costs.model_bytes / (1024 ** 2)
    pair_significant = int(paired.holm_p.lt(.05).sum())
    guide_results = (
        f"**官方全量，{total:,} 条。** 在种子 42 的 15 个主配置中，验证 Macro-F1 最高的是 "
        f"{focus.model_id}（{focus['模型']}，验证 {dev.loc[focus.model_id, 'macro_f1']:.4f}）。"
        f"冻结后它抓到 {int(focus.tp)}/{n_wrong} 条错误，误拦 {int(focus.fp)}/{n_correct} 条正确标题。"
        f"错误 F1 为 {focus.wrong_f1:.4f}，分层 bootstrap 95% 区间为 [{interval.lo95:.4f}, {interval.hi95:.4f}]。"
        f"非空与严格口径的错误 F1 分别为 {scopes.loc[focus.model_id, '非空错误 F1']:.4f}（n={n_text}）"
        f"和 {scopes.loc[focus.model_id, '严格错误 F1']:.4f}（n={n_strict}）。"
        f"固定微调方案下，SciBERT 相对 BERT 的错误 F1 差为 {delta('M11', 'M13')} 个百分点。"
        f"固定 MLP 宽度后加入格式特征的差值为 {delta('M14-no-structure', 'M14')} 个百分点。"
        "[全量结果与消融](experiment_report.md) · [正式指标](../results/metrics/official.csv)"
    )
    report = f"""# 基于多粒度文本表示与领域预训练语言模型的学术论文错误标题检测研究

## 1　摘要

CiteSeer 的标题字段可能混入目录、页眉或正文。本文以抽取字符串为唯一输入，比较词与字符统计、静态词向量及预训练语言模型。训练侧保留 {raw['splits']['train']['n']:,} 条，验证侧保留 {raw['splits']['validation']['n']:,} 条。以验证 Macro-F1 最高的主配置 {focus.model_id}（{focus['模型']}）为报告实例，其官方错误召回为 {focus.wrong_recall:.4f}，错误 F1 为 {focus.wrong_f1:.4f}，Macro-F1 为 {focus.macro_f1:.4f}。报告给出全部主配置、受控消融、三种评价口径，以及每个模型的误放与误拦代价。

## 2　研究背景

题名是检索入口，也参与去重、实体链接与引用匹配。课程示例的论文原题为 *The Social Life of Routers*，自动抽取却返回带页码的 *Call for Papers* 片段。面向管理员，分类器可按风险排序待核查的记录。漏检让错误元数据进入索引，误报则增加正常题名的复核成本。

## 3　相关工作

Wang 等从 CiteSeer 的 192 万余条记录抽取 1,000 条，报告其中有 439 个错误题名，借助本地 DBLP 和在线参照共修正 211 个。这里的分母是发现的错误，终点是修正成功。Rong 解释了上下文预测与负采样学习静态词向量的机制。BERT 通过双向 Transformer 学习上下文，SciBERT 进一步采用科学全文与专门词表。t-SNE 提供基于邻域相似度的二维投影。[教师文献与方法综述](literature_review.md)

参考项目 README 公布 NB、Word2Vec 和 BERT 的 F1 分别为 0.7976、0.8339、0.9083，代码把 Y（正确标题）作为正类并删除空文本。本项目以错误类为主要终点。比较参考结果时需同时对齐非空记录和正类定义，训练语料处理和选模流程的差异仍然存在。[参考版本与逐文件证据](reference_audit.md)

## 4　问题定义

令 x 为机器标题，y=1 表示提取错误，y=0 表示提取正确。分类器只使用 x 及从 x 计算的特征。空白字符串直接判为错误。若同一流畅字符串在一篇论文上抽取正确、在另一篇上抽错，文本分类器只能给出同样的判断。确认这种归属错误需要外部书目或原 PDF。

## 5　数据与审计

两份 GB18030 教师开发文件各有 118,079 个物理行。保留原始 ID 和原文。开发侧按 NFKC、大小写折叠及字母数字词元规范化去重。规范化键相同却标签冲突的记录一并移出，空白与无字母数字的记录保留在处置清单。有至少八词的标题生成去掉首词或尾词的签名，共享签名者分到同组。采用种子 42 的五折分层分组划分，取第一折为验证集，其余为训练集。

官方原始 {test['n']:,} 条，标注正确 {n_correct} 条、提取错误 {n_wrong} 条，缺标 {test['missing_labels']} 条。{test['empty']} 条空标题均标为错误。全流程覆盖 {total:,}/{test['n']:,}，非空覆盖 {n_text}/{test['n']:,}。严格口径在全流程中排除与实际使用的训练或验证标题重合或近似的 {raw['overlap']['near_development']} 条，覆盖 {n_strict}/{test['n']:,}。该口径继续包含空白规则覆盖的记录。分母差异保留在各表中。[数据审计与指纹](data_audit.md)

![训练、验证与官方测试的类别组成](../results/figures/class_balance.png)

## 6　方法与算法

**稀疏表示。** M1 手写多项式 NB，用 log P(c) + Σⱼxⱼ log P(j|c) 累加对数证据，条件概率采用加 α 平滑。M2 的词一至二元组及 M3 的字符三至五元组都采用训练侧平滑 IDF、对数 TF 及 L2 归一化，各分支词表上限 100,000。字符分支保留标点片段。M4 拼接两个分支，M5 在与 M2 一致的词表示上使用 LinearSVC。M0 按训练多数类预测非空文本。

**静态语义。** 在训练标题上以 Skip-gram 学习 100 维向量，窗口 5、最低词频 2、5 个负样本、10 个训练轮次、单线程。每种种子对应词表与向量，同种子消融共享它们。Mean、Max、Min 和按出现次数与训练 IDF 加权的平均值各占 100 维。原文格式统计占 15 维。M8 的 {wv['full_width']} 维特征标准化后进入线性 SVM。训练词表有 {wv['vocabulary']:,} 个词，验证集 {wv['validation']['rate']:.2%} 的词次无向量，{wv['validation']['all_oov']} 个标题全部词次无向量，其原始语义块置零。审计抽取 {len(wv['sampled_ids'])} 个验证样本，加权块有 {wv['nonzero_weighted_rows']} 行非零，{wv['weighted_differs_from_mean']} 行区别于均值。[词向量块检查](../results/metrics/word2vec_audit.json)

**上下文与格式融合。** BERT 和 SciBERT 都有 12 个编码块，隐状态宽度为 768。冻结模型以最后一层 CLS 或掩码均值接线性 SVM。均值排除 padding 和所有特殊 token，若无普通子词则回退到 CLS。微调模型用 CLS 加 dropout 及二类线性头。M14 将 CLS 和训练侧标准化的 15 个格式统计量拼接，输入 128 单元的 GELU 隐藏层。M14-no-structure 在相同位置输入零，保持分类头参数量、初始化种子和训练协议相同。[算法公式与张量解释](presentation_guide.md)

## 7　实验设计

共 {len(expected)} 个冻结实验。15 个主配置都使用完整训练、验证集及种子 42。M6、M8 另外分别运行种子 123 与 2026。用于重复的划分保持固定。传统主配置固定超参数。冻结编码器的 SVM 验证搜索 C ∈ {{0.01, 0.1, 1}}，微调使用验证 Macro-F1 选择 checkpoint。微调在 MPS 上以批量 32、动态 padding、长度上限 48 训练（两种 tokenizer 的训练集第 99 百分位均低于 48）。AdamW 使用学习率 2×10⁻⁵、weight decay 0.01、10% 线性 warmup 和梯度范数上限 1。训练精度为 {precision['chosen']}，验证和正式推理为 FP32，最多 3 轮，验证 Macro-F1 首次下降后停训。[复现配置与设备基准](reproduction.md)

判别阈值固定为原始间隔 0。非空排序分数为 2/π × arctan(间隔)，数值越大越倾向错误，空输入的规则分数为 1。ROC-AUC 与平均精确率 AP 评价此排序，AP 以召回率增量加权精确率。主要差异指标是错误类 F1。预设六组对照，在相同 ID 上进行双侧精确 McNemar 检验并按 Holm 法校正。对固定模型的错误 F1 及其差值，按真实类别分层进行 2,000 次配对 bootstrap，取百分位 95% 区间。[冻结清单](../configs/frozen.json)

## 8　主要结果

**官方全量，n={total:,}，种子 42。** 错误类是提取失败。对任一模型，单标签二分类的 Micro-F1 等于准确率。其他平均方式、两类的精确率与召回率、覆盖率及混淆计数均可从原始表复核。[完整指标](../results/metrics/official.csv)

{table(primary, ["model_id", "模型", "accuracy", "wrong_precision", "wrong_recall", "wrong_f1", "correct_f1", "macro_f1", "roc_auc", "average_precision"])}

**三种口径。** 第一列 F1 与末两列错误计数来自官方全量，中间两列 F1 动用了不同分母。严格口径同时改变了样本构成，其变化只能作为重合风险的敏感性分析。[非空指标](../results/metrics/nonempty.csv) · [严格指标](../results/metrics/strict.csv)

{table(scopes, ["model_id", "wrong_f1", "非空错误 F1", "严格错误 F1", "fn", "fp"])}

词级 NB（RQ1）在官方集得到错误精确率 {summary.loc['M2', 'wrong_precision']:.4f}、召回率 {summary.loc['M2', 'wrong_recall']:.4f}。与多数类加空白规则（错误 F1 {summary.loc['M0', 'wrong_f1']:.4f}）对照，M2 的错误 F1 差为 {delta('M0', 'M2')} 个百分点。在相同分类器下换为字符表示（RQ2），错误 F1 差为 {delta('M2', 'M3')} 个百分点。该比较检验特征粒度对整体判别的影响，特定 OCR 错误的机制仍需逐条证据。[混淆矩阵](../results/figures/confusion_scope01_01.png) · [ROC 与 PR 曲线](../results/figures/roc_pr_scope01_01.png)

## 9　消融、统计与领域对照

各列为 B 减 A 的**百分点**变化。冻结 SVM 与微调线性头之间属于整条流程比较。固定模型和分类头、只改变输入块的比较可用于解释特征的增量。

{table(effects)}

RQ3 中，三池化相对均值改变错误 F1 {delta('M6','M7')} 个百分点。在已有加权块时增加格式特征改变 {delta('multi_weighted','M8')} 个百分点。RQ4 中，冻结 BERT 的 CLS 换为均值改变 {delta('M9','M10')} 个百分点，冻结 CLS 流程换为端到端监督学习改变 {delta('M9','M11')} 个百分点。RQ5 中，同方案微调的 SciBERT 相对 BERT 改变 {delta('M11','M13')} 个百分点。RQ6 中，格式特征单独分类的错误 F1 为 {summary.loc['format_only','wrong_f1']:.4f}，在相同 MLP 中启用格式输入改变 {delta('M14-no-structure','M14')} 个百分点。

**预设配对比较。** 下表的错误 F1 差与 95% 区间以 0–1 为单位。仅 A 或 B 正确的计数用于比较正确率。六项中 {pair_significant} 项的 Holm 校正 p < 0.05。各 F1 区间为单项区间，校正后的 p 对应 McNemar 的正确率检验。[全部配对结果](../results/metrics/paired.csv)

{table(paired, paired_cols)}

**独立训练种子。** 下表列出每次在同一批官方标题上的结果和各自耗时。标准差分母为种子数减一，衡量训练随机性。这里总共仍只有 {total:,} 个官方样本。[三种子统计](../results/metrics/seeds.csv)

{table(seed_runs, ["model_id", "seed", "n_train", "n", "wrong_f1", "macro_f1", "train_seconds"])}

{table(seed_stats, ["model_id", "mean", "sample_sd"])}

**NB 小样本参数研究。** 在固定 {int(trial.train_n):,} 条训练与 {int(trial.validation_n):,} 条验证标题上，{len(curve)} 个单项改动或基线配置中，验证 Macro-F1 最高的候选为 `{trial.trial}`（{trial.macro_f1:.4f}）。该探索与全量主实验分别记录。[NB 搜索与一致性核查](../results/metrics/nb_search.csv)

**科学词表。** 以 BERT 和 SciBERT 的普通子词数将 {n_text} 个非空官方标题分为三组。较少的子词可能来自科学词汇的整词覆盖，也可能与标点或字符噪声有关。分组是可观察的代理变量。两种发布模型还同时改变了预训练语料与参数，故其差值不能进一步分解为词表或语料的单独贡献。[标题级切分长度](../results/metrics/tokenizer_comparison.csv)

{table(domain, ["cohort", "model_id", "n", "wrong", "wrong_recall", "wrong_f1", "macro_f1"])}

训练损失和每轮验证指标可用于复核最优轮次。训练误差继续下降时，验证指标可能已经饱和。[BERT 学习曲线](../results/figures/training_m11.png) · [SciBERT 学习曲线](../results/figures/training_m13.png)

## 10　鲁棒性

固定抽取每类 128 条验证标题。下表为 {focus.model_id}。翻转率分母是本项扰动下字符串确实改变的样本数。原错误 F1 与改动后 F1 也只比较同一组实际改动样本。对于待重标的扰动以及没有发生文本变化的行，破折号表示相应指标不适用。[所有模型和完整分母](../results/metrics/robustness.csv) · [独立复算用逐条扰动预测](../results/predictions/robustness/)

{table(robust, robust_cols)}

## 11　特征空间

在相同的 {len(manifest['test_ids'])} 个非空官方样本上比较不同模型的真实分类输入，并加入 192 条训练样本绘制联合图。稀疏输入用 TruncatedSVD，密集表示用 PCA，预降至最多 50 维，再运行二维 t-SNE（perplexity 30，最多 1,000 次迭代）。Word2Vec 另比较原始均值和标准化后的分类输入。共生成 {len(manifest['views'])} 个视图。对冻结与微调 BERT，分别读取第 1–12 层的 CLS。24 个图以同一批 ID 刚性对齐，允许旋转或反射。颜色标记真实类别，绿色正确、红色错误。局部混合可用于选取读例，独立投影的面积、距离及旋转后的方向均不能解释为分类器的效果量。[视图与参数清单](../results/embeddings/manifest.json) · [训练与测试联合图](../results/embeddings/classifiers_joint.png) · [逐层图](../results/embeddings/bert_layers_test.png)

![相同测试标题上的分类输入投影](../results/embeddings/classifiers_test.png)

**局部混合的读法。** 对同一批有坐标的标题，在各模型的二维图内查找离每个点最近的十个其他点，计算同类点占比，再分别在真实正确和错误两组求均值。数值可与图中的红绿混合程度对应，反映了特定采样和投影中的局部结构。监督分类器在原始特征空间作决策，表中的邻域比例不能替代官方错误召回。

{table(neighborhoods)}

## 12　错误案例

{case_section()}

规则标签描述文本可见的线索，允许重叠。FN 对应真实错误被放过，FP 对应真实正确被误拦。按各类别内具有该线索的全部标题作分母，可计算条件漏检或误报率。[逐例记录](../results/metrics/cases.csv) · [各线索的错误率](../results/metrics/errors.csv)

## 13　计算与推理效率

下表为本机的单次测量。加载用时与 {total:,} 条的完整批量推理分别计时。全程推理包含标题变换、分类和规则处理。格式、稀疏向量、词向量或 Transformer 前向均计入推理特征用时。加载器依赖按磁盘文件大小合计，1 MiB 为 2²⁰ 字节。微调模型的本地加载器同时读取基础权重及完整监督 checkpoint，合计中包含重复的编码器参数。[逐运行原始计时](../results/logs/)

{table(costs, ["model_id", "train_seconds", "load_seconds", "feature_seconds", "head_seconds", "infer_seconds", "throughput", "加载器依赖 MiB"])}

RQ7 中，M8、M11、M13 的批量推理吞吐分别为 {costs.loc['M8','throughput']:,.1f}、{costs.loc['M11','throughput']:,.1f}、{costs.loc['M13','throughput']:,.1f} 条/秒。Word2Vec 计入单独部署该方案所需的共享词向量训练。深度模型的每轮计时含验证，M11 中断后重跑的未完成轮次未计入正式训练秒数。冻结 M10 可复用 M9 的向量缓存，两行训练时间反映实际运行时的缓存状态。部署用时还随批量、机器温度与缓存变化。误报、漏检及计算代价需结合使用场景解释。

## 14　局限性

开发正负例来自不同文件，文本来源差异可能形成可利用的线索。静态词向量遇到全 OOV 时依赖其余特征和分类器偏置，uncased 编码器处理长输入时还涉及截断。近重复签名可漏检 OCR 改写。严格口径仍包含测试集内部的重复。分层 bootstrap 将类内记录按独立单元抽样，存在记录相关性时，区间可能偏窄。重复训练仅覆盖 M6、M8。深度初始化与多设备耗时的波动、跨来源泛化，以及从原文确认题名归属的成功率均需额外证据。

## 15　结论

{focus.model_id} 在验证集取得主配置最高 Macro-F1 {dev.loc[focus.model_id, 'macro_f1']:.4f}。冻结后对官方 {total:,} 条文本，它识别到 {int(focus.tp)}/{n_wrong} 个错误，误报 {int(focus.fp)}/{n_correct} 个正确标题。其官方错误 F1 的分层 bootstrap 95% 区间为 [{interval.lo95:.4f}, {interval.hi95:.4f}]，非空文本的错误 F1 为 {scopes.loc[focus.model_id,'非空错误 F1']:.4f}。三种口径共同给出全流程检测、非空文本判别及重合风险下的效果。每个值均保留原始预测以供复算。

## 16　参考文献

1. Wang, Y., Zhang, H., Li, Y., et al. *A Data Cleaning Method for CiteSeer Dataset*. WISE, 2016. [教师原文](../references/WISE16.pdf)
2. Rong, X. *Word2vec Parameter Learning Explained*. 2014. [教师原文](../references/w2vexp.pdf) · [arXiv](https://arxiv.org/abs/1411.2738)
3. Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL, 2019. [ACL Anthology](https://aclanthology.org/N19-1423/)
4. Beltagy, I., Lo, K., Cohan, A. *SciBERT: A Pretrained Language Model for Scientific Text*. EMNLP-IJCNLP, 2019. [ACL Anthology](https://aclanthology.org/D19-1371/)
5. van der Maaten, L., Hinton, G. *Visualizing Data using t-SNE*. JMLR 9, 2579–2605, 2008. [教师原文](../references/tsne.pdf) · [JMLR](https://www.jmlr.org/papers/v9/vandermaaten08a.html)
"""
    update_guide(guide_results)
    output = DOC / "experiment_report.md"
    output.write_text(report, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
