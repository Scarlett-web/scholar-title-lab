"""Start the local research dashboard with scripts/local.sh -m streamlit run app.py."""
import json
import math
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from scholar_title import registry
from scholar_title.data import source_rows
from scholar_title.structure import FEATURE_NAMES, structure_features


ROOT = Path(__file__).resolve().parent
CLASSES = {0: "正确标题", 1: "错误标题"}
COLORS = {"正确标题": "#247c55", "错误标题": "#b24040"}
SCOPES = {"official": "官方全流程", "nonempty": "仅非空机器标题", "strict": "排除与开发集重叠"}
MAIN_MODELS = [f"M{i}" for i in range(15)]
MODEL_NAMES = dict(zip(MAIN_MODELS, [
    "多数类基线", "词频 NB", "词 TF-IDF NB", "字符 TF-IDF NB", "词与字符 TF-IDF NB",
    "词 TF-IDF SVM", "Word2Vec 平均池化", "Word2Vec 多池化", "Word2Vec 加权与格式融合",
    "冻结 BERT CLS", "冻结 BERT Mean", "微调 BERT", "冻结 SciBERT Mean", "微调 SciBERT",
    "BERT 与格式融合",
], strict=True))
METRICS = {
    "wrong_f1": "错误标题 F1", "wrong_recall": "错误标题召回率", "wrong_precision": "错误标题精确率",
    "accuracy": "准确率", "macro_f1": "Macro-F1", "micro_f1": "Micro-F1",
    "correct_f1": "正确标题 F1", "correct_recall": "正确标题召回率", "correct_precision": "正确标题精确率",
    "balanced_accuracy": "平衡准确率", "weighted_f1": "加权 F1", "roc_auc": "ROC-AUC",
    "average_precision": "平均精确率（AP）",
}
COSTS = {
    "train_seconds": "训练用时（秒）", "infer_seconds": "完整官方测试推理用时（秒）",
    "throughput": "完整官方测试吞吐量（条/秒）", "model_bytes": "部署文件大小（字节）",
}
CLUES = {
    "at_most_three_tokens": "至多三个词", "starts_lowercase": "以小写字母开头",
    "ends_connector": "末尾为连接词", "contains_citation_or_url": "含引文格式或 URL",
    "contains_replacement_or_control": "含替换字符或控制字符", "unbalanced_brackets": "括号不平衡",
    "contains_digit": "含数字", "contains_non_ascii": "含非 ASCII 字符",
    "no_rule_triggered": "未触发规则",
}


@st.cache_data(show_spinner=False, max_entries=8)
def read_file(path, mtime):
    # The modification time participates in Streamlit's cache identity.
    if path.suffix == ".csv":
        return pd.read_csv(path, keep_default_na=False)
    return pd.read_json(path, lines=True, dtype=False)


def read(path):
    return read_file(path, path.stat().st_mtime_ns)


def metrics(name):
    path = ROOT / "results" / "metrics" / f"{name}.csv"
    return read(path) if path.exists() else pd.DataFrame()


def predictions(experiment):
    return read(ROOT / "results" / "predictions" / f"{experiment}.jsonl")


def subset(frame, column, label, key):
    options = sorted(frame[column].dropna().unique().tolist(), key=str)
    chosen = st.multiselect(label, options, key=key)
    return frame[frame[column].isin(chosen)] if chosen else frame


def table(frame, key):
    page_size = 100
    pages = math.ceil(len(frame) / page_size)
    page_number = 1
    if pages > 1:
        page_number = st.number_input("结果页码", 1, pages, key=f"page_{key}")
    start = (page_number - 1) * page_size
    end = min(start + page_size, len(frame))
    st.caption(f"共 {len(frame):,} 条，当前显示第 {start+1:,}–{end:,} 条。" if len(frame) else "共 0 条。")
    st.dataframe(frame.iloc[start:end], hide_index=True, width="stretch")
    if len(frame) and st.checkbox("准备下载当前筛选结果", key=f"prepare_{key}"):
        st.download_button("下载 CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{key}.csv", mime="text/csv", key=f"download_{key}", on_click="ignore")


def has_official_results():
    return (ROOT / "configs/frozen.json").is_file() and (ROOT / "results/metrics/official.csv").is_file()


def official_ready():
    if has_official_results():
        return True
    st.info("正式结果将在全部配置冻结并完成官方评估后载入。")
    return False


def compare_chart(frame, metric, identifier="model_id"):
    fig = px.bar(frame, x=metric, y=identifier, orientation="h", hover_data=["experiment_id"],
                 labels={metric: (METRICS | COSTS)[metric]}, color_discrete_sequence=["#377d79"])
    fig.update_layout(height=max(260, 34 * len(frame) + 40),
                      yaxis={"categoryorder": "total ascending", "title": ""},
                      margin=dict(l=8, r=25, t=10, b=35))
    if metric in METRICS:
        fig.update_xaxes(range=[0, 1.02], tickformat=".0%")
    st.plotly_chart(fig, width="stretch")


def overview():
    st.title("Scholar Title Lab")
    st.write("学术论文错误标题检测 · 信息检索实验二")
    st.write("CiteSeer 从论文抽取标题时，有时会抓取页眉、正文或截断的片段。本实验只读取机器标题，比较词项、字符、词向量和预训练语言模型识别这些错误的效果。")
    entries = registry.completed()
    audit = json.loads((ROOT / "results/metrics/data_audit.json").read_text())["splits"]
    official = metrics("official") if has_official_results() else pd.DataFrame()
    main_count = len({m for _, m, _, _ in entries.values() if m in MAIN_MODELS})
    a, b, c, d = st.columns(4)
    a.metric("训练标题", f"{audit['train']['n']:,}")
    b.metric("验证标题", f"{audit['validation']['n']:,}")
    c.metric("官方测试标题", f"{audit['test']['n']:,}")
    d.metric("已训练主模型", f"{main_count} / {len(MAIN_MODELS)}")
    if official.empty:
        frame = metrics("validation")
        st.subheader("验证集表现")
        st.caption("验证集用于选择配置。官方测试结果将在冻结并完成评估后展示。")
    else:
        frame = official
        st.subheader("错误标题识别效果")
        st.caption(f"官方全流程 · {len(official)} 个实验 · 主模型采用种子 42")
    if not frame.empty:
        main = frame[frame.seed.eq(42) & frame.model_id.isin(MAIN_MODELS)].copy()
        main["模型"] = main.model_id + " · " + main.model_id.map(MODEL_NAMES)
        compare_chart(main, "wrong_f1", "模型")
    st.caption("正确标题记为 0，错误标题记为 1。错误标题 F1 综合衡量误报与漏检。")


@st.cache_data(show_spinner=False, max_entries=1)
def original_data(identity, manifest_mtime):
    raw = pd.DataFrame(source_rows())
    manifest = read(ROOT / "data/splits/manifest.jsonl")[["id", "reason", "split"]]
    return raw.merge(manifest, on="id", validate="one_to_one")


def dataset():
    st.title("数据浏览")
    sources = ["训练划分", "验证划分", "原始正负训练文件"]
    if has_official_results():
        sources.insert(0, "官方测试")
    source = st.selectbox("数据来源", sources)
    if source == "原始正负训练文件":
        manifest = ROOT / "data/splits/manifest.jsonl"
        frame = original_data((ROOT / "data/splits/identity.json").read_text(), manifest.stat().st_mtime_ns)
    else:
        split = {"官方测试": "test", "训练划分": "train", "验证划分": "validation"}[source]
        frame = read(ROOT / f"data/processed/{split}.jsonl")
    frame = frame.copy()
    frame["类别"] = frame.label.map(CLASSES).fillna("无标注")
    frame["字符数"] = frame.title.str.len()
    # Compute before filtering: each duplicate is defined against the entire source.
    frame["原文重复"] = frame.title.duplicated(keep=False)
    max_chars = max(1, int(frame["字符数"].max()))
    a, b, c = st.columns(3)
    with a:
        frame = subset(frame, "类别", "类别", "dataset_class")
    with b:
        bounds = st.slider("字符数", 0, max_chars, (0, max_chars), key=f"length_{source}")
    flags = ["全部", "空白标题", "原文重复", "含非 ASCII 字符", "含控制字符", "含 URL"]
    if source == "官方测试":
        flags.append("与开发集重叠")
    if source == "原始正负训练文件":
        flags.extend(["清单标为重复", "清单标为冲突"])
    with c:
        flag = st.selectbox("记录特征", flags)
    masks = {
        "空白标题": lambda: frame.title.str.strip().eq(""),
        "原文重复": lambda: frame["原文重复"],
        "含非 ASCII 字符": lambda: frame.title.str.contains(r"[^\x00-\x7f]"),
        "含控制字符": lambda: frame.title.str.contains(r"[\x00-\x1f\x7f-\x9f]"),
        "含 URL": lambda: frame.title.str.contains(r"https?://|www\.", case=False),
        "与开发集重叠": lambda: frame.near_development,
        "清单标为重复": lambda: frame.reason.eq("duplicate"),
        "清单标为冲突": lambda: frame.reason.eq("conflict"),
    }
    if flag != "全部":
        frame = frame[masks[flag]()]
    query = st.text_input("搜索标题")
    frame = frame[frame["字符数"].between(*bounds) & frame.title.str.contains(query, case=False, regex=False)]
    counts = frame["类别"].value_counts().rename_axis("类别").reset_index(name="标题数")
    if not counts.empty:
        fig = px.bar(counts, x="类别", y="标题数", color="类别", color_discrete_map=COLORS,
                     height=245, text_auto=True)
        fig.update_layout(showlegend=False, margin=dict(t=12, b=32))
        st.plotly_chart(fig, width="stretch")
    leading = ["id", "title", "类别", "字符数"]
    table(frame[leading + [col for col in frame if col not in leading]], "dataset")


def comparison():
    st.title("模型比较")
    if not official_ready():
        return
    scope = st.selectbox("评估样本", list(SCOPES), format_func=SCOPES.get)
    frame = metrics(scope)
    if frame.empty:
        st.info("当前口径的正式评估表尚未生成。")
        return
    frame = subset(frame, "train_scope", "训练规模", "comp_scope")
    frame = subset(frame, "experiment_id", "筛选实验", "comp_exp")
    if frame.empty:
        st.info("当前选择没有匹配的实验。")
        return
    metric = st.selectbox("指标", list(METRICS | COSTS), format_func=(METRICS | COSTS).get)
    st.caption(f"{SCOPES[scope]} · 每个实验评估 {int(frame.n.iloc[0]):,} 条 · 覆盖率 {frame.coverage.iloc[0]:.1%}")
    compare_chart(frame, metric, "experiment_id")
    experiment = st.selectbox("查看单个实验", frame.experiment_id)
    row = frame.loc[frame.experiment_id.eq(experiment)].iloc[0]
    pred = predictions(experiment).dropna(subset=["label"])
    if scope == "nonempty":
        pred = pred.loc[~pred.empty_rule]
    if scope == "strict":
        pred = pred.loc[~pred.near_development]
    a, b = st.columns(2)
    with a:
        fig = px.imshow([[row.tn, row.fp], [row.fn, row.tp]], x=list(CLASSES.values()),
                        y=list(CLASSES.values()), text_auto="d", color_continuous_scale="Blues",
                        labels={"x": "预测类别", "y": "真实类别", "color": "标题数"})
        fig.update_layout(title="混淆矩阵", coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
    with b:
        kind = st.radio("曲线", ["ROC", "Precision–Recall"], horizontal=True)
        if kind == "ROC":
            x, y, _ = roc_curve(pred.label, pred.score)
            axes = ("假阳性率", "错误标题召回率")
        else:
            y, x, _ = precision_recall_curve(pred.label, pred.score)
            axes = ("错误标题召回率", "错误标题精确率")
        fig = px.line(x=x, y=y, labels={"x": axes[0], "y": axes[1]},
                      line_shape="linear" if kind == "ROC" else "hv")
        if kind == "ROC":
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color="#899", dash="dot"))
        else:
            fig.add_hline(y=pred.label.mean(), line_color="#899", line_dash="dot")
        fig.update_xaxes(range=[0, 1.01])
        fig.update_yaxes(range=[0, 1.02])
        st.plotly_chart(fig, width="stretch")
    comparison_details(frame, scope)


def comparison_details(frame, scope):
    panels = ["当前指标", "消融比较", "运行效率"]
    if scope == "official":
        panels += ["多随机种子", "配对检验", "鲁棒性（验证集）"]
    panel = st.selectbox("实验明细", panels)
    if panel == "消融比较":
        from scholar_title.figures import ABLATIONS
        group = st.selectbox("消融主题", list(ABLATIONS))
        selected = frame[frame.seed.eq(42) & frame.model_id.isin(ABLATIONS[group])]
        table(selected[["experiment_id", "n", "wrong_precision", "wrong_recall", "wrong_f1", "macro_f1"]],
              "ablation")
    elif panel == "运行效率":
        st.caption("推理用时和吞吐量均在完整官方测试上测得。训练耗时包含可归属的特征计算。")
        table(frame[["experiment_id", "n_train", *COSTS]], "cost")
    elif panel == "多随机种子":
        seeds = metrics("seeds")
        if not seeds.empty:
            seeds = seeds[seeds.model_id.isin(frame.model_id) & seeds.n_seeds.gt(1)]
        st.caption("按模型汇总所有重复训练。sample_sd 是各训练种子之间的样本标准差。")
        table(seeds, "seeds")
    elif panel == "配对检验":
        paired = metrics("paired")
        if not paired.empty:
            paired = paired[paired.left.isin(frame.experiment_id) & paired.right.isin(frame.experiment_id)]
        st.caption("差值方向为右侧模型减左侧模型。主比较另报告 Holm 校正后的 McNemar p 值。")
        table(paired, "paired")
    elif panel == "鲁棒性（验证集）":
        robust = metrics("robustness")
        if not robust.empty:
            robust = robust[robust.experiment_id.isin(frame.experiment_id)]
        st.caption("翻转率的分母是该扰动实际改变的验证标题数。仅在假定标签保持的扰动上计算性能变化。")
        table(robust, "robustness")
    else:
        table(frame, "compare")


def embeddings():
    st.title("表示空间")
    manifest_path = ROOT / "results/embeddings/manifest.json"
    if not has_official_results() or not manifest_path.is_file():
        st.info("等待正式评估后的 t-SNE 坐标。")
        return
    manifest = json.loads(manifest_path.read_text())
    view = st.selectbox("模型与投影", list(manifest["views"]))
    meta = manifest["views"][view]
    frame = read(manifest_path.parent / meta["csv"]).copy()
    frame["真实类别"] = frame.label.map(CLASSES)
    frame["预测类别"] = frame.prediction.map(CLASSES)
    frame["数据划分"] = frame.split.map({"train": "训练", "test": "官方测试"})
    frame["判别"] = frame.correct.map({True: "命中", False: "误判"})
    a, b = st.columns(2)
    with a:
        frame = subset(frame, "数据划分", "数据划分", "embed_split")
    with b:
        frame = subset(frame, "真实类别", "真实类别", "embed_class")
    if st.checkbox("只看误分类"):
        frame = frame[~frame.correct]
    st.caption(f"{meta['experiment_id']} · 当前 {len(frame):,} 个样本 · 原始 {meta['original_dimensions']} 维")
    fig = px.scatter(frame, x="x", y="y", color="真实类别", symbol="判别",
                     symbol_map={"命中": "circle", "误判": "x"},
                     color_discrete_map=COLORS, hover_name="title",
                     hover_data={"id": True, "预测类别": True, "score": ":.4f", "判别": True,
                                 "数据划分": True, "x": False, "y": False},
                     labels={"id": "样本 ID", "score": "错误标题分数"}, height=550)
    fig.update_layout(xaxis_title="t-SNE 1", yaxis_title="t-SNE 2", dragmode="pan")
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": True})
    st.caption("圆点表示分类命中，叉号表示误判。位置反映本次投影的局部邻域。不同投影的轴与簇间距离缺少共同尺度。")


def errors():
    st.title("错误分析")
    if not official_ready():
        return
    official = metrics("official")
    experiments = official.experiment_id.tolist()
    experiment = st.selectbox("实验", experiments)
    frame = predictions(experiment).dropna(subset=["label"]).copy()
    other = st.selectbox("对照实验", ["无"] + [e for e in experiments if e != experiment])
    if other != "无":
        reference = predictions(other)[["sample_id", "prediction", "score"]]
        frame = frame.merge(reference, on="sample_id", validate="one_to_one", suffixes=("", "_对照"))
        if st.checkbox("仅显示模型分歧"):
            frame = frame[frame.prediction.ne(frame.prediction_对照)]
    direction = st.radio("错误方向", ["全部", "漏检错误标题", "误报正确标题"], horizontal=True)
    if direction == "漏检错误标题":
        frame = frame[frame.label.eq(1) & frame.prediction.eq(0)]
    elif direction == "误报正确标题":
        frame = frame[frame.label.eq(0) & frame.prediction.eq(1)]
    from scholar_title.analysis import tags
    frame["文本线索"] = frame.title.map(lambda t: " | ".join(CLUES.get(tag, tag) for tag in tags(t)))
    choices = sorted({tag for value in frame["文本线索"] for tag in value.split(" | ")})
    clue = st.selectbox("启发式文本线索", ["全部", *choices])
    if clue != "全部":
        frame = frame[frame["文本线索"].map(lambda s: clue in s.split(" | "))]
    query = st.text_input("标题包含")
    descending = st.checkbox("按错误标题分数从高到低", value=True)
    frame = frame[frame.title.str.contains(query, case=False, regex=False)].sort_values(
        "score", ascending=not descending)
    if len(frame):
        sid = st.selectbox("查看标题详情", frame.sample_id.tolist())
        record = frame.loc[frame.sample_id.eq(sid)].iloc[0]
        st.text(record.title or "（空机器标题）")
        st.caption(f"{sid} · 真实为{CLASSES[record.label]} · 模型判为{CLASSES[record.prediction]} · 错误标题分数 {record.score:.4f}")
        if other != "无":
            st.caption(f"{other} · 判为{CLASSES[record.prediction_对照]} · 错误标题分数 {record.score_对照:.4f}")
        test = read(ROOT / "data/processed/test.jsonl")
        human = test.loc[test.id.eq(sid), "reference_title"].iloc[0]
        if pd.notna(human) and str(human).strip():
            st.text(f"人工参照标题 · {human}")
    table(frame, "errors")


@st.cache_resource(max_entries=1, show_spinner=False)
def get_model(experiment, stamp):
    return registry.load(experiment)


def live():
    st.title("实时预测")
    entries = registry.completed()
    pending = [m for m in MAIN_MODELS if m not in {row[1] for row in entries.values()}]
    if pending:
        st.caption("尚未完成训练的主模型 · " + "、".join(pending))
    if not entries:
        st.info("还没有训练完成的本地模型。")
        return
    defaults = [e for e in ("classic_M2_s42", "classic_M8_s42", "deep_M11_s42") if e in entries]
    with st.form("live"):
        chosen = st.multiselect("本地模型", sorted(entries), default=defaults or [next(iter(entries))])
        title = st.text_area("机器提取的标题", height=100)
        submit = st.form_submit_button("运行预测", type="primary")
    if not submit:
        return
    if not chosen:
        st.info("请选择模型。")
        return
    output = []
    for experiment in chosen:
        path, _, _, family = entries[experiment]
        metadata = path / ("meta.json" if family == "classic" else "completion.json")
        with st.spinner("载入 " + experiment):
            model = get_model(experiment, metadata.stat().st_mtime_ns)
            start = time.perf_counter()
            pred, score, margin, _, _ = model.measured([title])
            output.append({"实验": experiment, "判断": CLASSES[int(pred[0])], "错误标题分数": float(score[0]),
                           "原始决策值": None if pd.isna(margin[0]) else float(margin[0]),
                           "推理毫秒": 1000 * (time.perf_counter() - start)})
        del model
    frame = pd.DataFrame(output)
    if len(frame) > 1:
        st.subheader("模型存在分歧" if frame["判断"].nunique() > 1 else "模型判断一致")
    else:
        st.subheader("预测结果")
    st.text(f"输入标题 · {title}" if title.strip() else "空白输入 · 统一规则判为错误标题")
    st.dataframe(frame, hide_index=True, width="stretch")
    st.caption("有界分数为 2/π × arctan(原始决策值)，越高越倾向提取错误。空白输入赋 1。推理耗时从模型载入后开始计时。")
    st.download_button("下载本次预测", frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name="live_prediction.csv", mime="text/csv", on_click="ignore")
    st.subheader("标题格式特征")
    st.dataframe(pd.DataFrame({"格式特征": FEATURE_NAMES, "取值": structure_features([title])[0]}),
                 hide_index=True, width="stretch")


PAGES = {"研究概览": overview, "数据浏览": dataset, "模型比较": comparison, "表示空间": embeddings,
         "错误分析": errors, "实时预测": live}


def main():
    st.set_page_config(page_title="Scholar Title Lab", layout="wide")
    st.markdown(
        "<style>.block-container{max-width:1200px;padding-top:2.8rem}h1,h2{letter-spacing:-.025em}"
        "[data-testid=stMetric]{border:1px solid #dce2df;padding:12px 16px;border-radius:12px}</style>",
        unsafe_allow_html=True,
    )
    st.sidebar.title("Scholar Title Lab")
    PAGES[st.sidebar.radio("研究工作区", list(PAGES))]()


if __name__ == "__main__":
    main()
