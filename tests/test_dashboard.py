"""Exercise the dashboard with isolated fixtures and one real local NB pipeline."""
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from scholar_title.evaluation import metrics


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    # Tiny synthetic titles only. Nothing in results/ is generated or replaced.
    import app
    monkeypatch.setattr(app, "ROOT", tmp_path)
    metric_dir = tmp_path / "results/metrics"
    metric_dir.mkdir(parents=True)
    labels = [0, 1, 1, 0]
    titles = ["Example Title", "", "duplicate", "duplicate"]
    data = [dict(id=f"fixture-{i}", title=t, label=y, reference_title=f"Reference {i}",
                 near_development=i == 3) for i, (t, y) in enumerate(zip(titles, labels))]
    for split in ("test", "train", "validation"):
        write_jsonl(tmp_path / f"data/processed/{split}.jsonl", data)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/frozen.json").write_text("{}")
    audit = {"splits": {k: {"n": len(data)} for k in ("train", "validation", "test")}}
    (metric_dir / "data_audit.json").write_text(json.dumps(audit))
    summaries = {}
    for model, decisions in [("M2", [0, 1, 0, 0]), ("M3", [0, 1, 1, 1])]:
        eid = f"fixture_{model}"
        records = [dict(sample_id=row["id"], title=row["title"], label=row["label"], prediction=p,
                        score=0.8 if p else -0.8, correct=p == row["label"],
                        empty_rule=not row["title"], near_development=row["near_development"])
                   for row, p in zip(data, decisions)]
        write_jsonl(tmp_path / f"results/predictions/{eid}.jsonl", records)
        for scope in ("official", "nonempty", "strict"):
            subset = [r for r in records if (scope != "nonempty" or not r["empty_rule"])
                      and (scope != "strict" or not r["near_development"])]
            result = metrics([r["label"] for r in subset], [r["prediction"] for r in subset],
                             [r["score"] for r in subset], len(data))
            summaries.setdefault(scope, []).append(dict(experiment_id=eid, model_id=model, seed=42,
                train_scope="full", train_seconds=2., infer_seconds=.5, throughput=8.,
                n_train=len(data), model_bytes=1000, **result))
    for scope, rows in summaries.items():
        pd.DataFrame(rows).to_csv(metric_dir / f"{scope}.csv", index=False)
    folder = tmp_path / "results/embeddings"
    folder.mkdir()
    coordinates = pd.DataFrame(records).rename(columns={"sample_id": "id"}).assign(
        x=[0., 1., 3., 4.], y=[2., 3., 0., 1.], split="test")
    coordinates.to_csv(folder / "example.csv", index=False)
    views = {"example": {"csv": "example.csv", "experiment_id": eid, "original_dimensions": 12}}
    (folder / "manifest.json").write_text(json.dumps({"views": views}))
    return tmp_path


def page(function):
    state = AppTest.from_string(f"from app import {function}\n{function}()", default_timeout=40).run()
    assert not state.exception
    return state


def select(state, group, label, value):
    element = next(e for e in getattr(state, group) if e.label == label)
    element.set_value(value).run()
    assert not state.exception


def test_dataset_duplicates_and_freeze_boundary(dashboard):
    state = page("dataset")
    select(state, "multiselect", "类别", ["错误标题"])
    select(state, "selectbox", "记录特征", "原文重复")
    assert state.dataframe[0].value.id.tolist() == ["fixture-2"]
    select(state, "text_input", "搜索标题", "missing")
    assert state.dataframe[0].value.empty
    (dashboard / "configs/frozen.json").unlink()
    (dashboard / "data/processed/test.jsonl").unlink()
    state = page("dataset")
    assert "官方测试" not in state.selectbox[0].options
    assert page("comparison").info


def test_scope_filter_and_ablation(dashboard):
    state = page("comparison")
    select(state, "selectbox", "评估样本", "strict")
    select(state, "radio", "曲线", "Precision–Recall")
    select(state, "selectbox", "实验明细", "消融比较")
    assert set(state.dataframe[0].value.n) == {3}
    select(state, "multiselect", "筛选实验", ["fixture_M2"])
    assert state.dataframe[0].value.experiment_id.tolist() == ["fixture_M2"]
    assert "配对检验" not in next(e.options for e in state.selectbox if e.label == "实验明细")


def test_errors_and_hover_fields(dashboard):
    state = page("errors")
    select(state, "selectbox", "对照实验", "fixture_M3")
    select(state, "checkbox", "仅显示模型分歧", True)
    select(state, "radio", "错误方向", "漏检错误标题")
    assert state.dataframe[0].value.sample_id.tolist() == ["fixture-2"]
    assert any("Reference 2" in item.value for item in state.text)
    state = page("embeddings")
    select(state, "checkbox", "只看误分类", True)
    assert any("当前 1 个样本" in item.value for item in state.caption)
    plot = json.loads(state.get("plotly_chart")[0].proto.spec)
    assert plot["data"][0]["marker"]["symbol"] == "x"
    for label in ("样本 ID", "预测类别", "错误标题分数", "数据划分", "真实类别"):
        assert label in plot["data"][0]["hovertemplate"]


def test_live_input_calls_real_nb():
    state = page("live")
    state.multiselect[0].set_value(["classic_M2_s42"])
    state.text_area[0].set_value("Learning to Rank for Information Retrieval")
    state.button[0].click().run()
    assert not state.exception
    predicted = state.dataframe[0].value.iloc[0]
    from scholar_title.registry import load
    labels, scores = load("classic_M2_s42").predict_scores(["Learning to Rank for Information Retrieval"])
    assert predicted["判断"] == ("错误标题" if labels[0] else "正确标题")
    assert predicted["错误标题分数"] == pytest.approx(scores[0])
    state.text_area[0].set_value(" \t")
    state.button[0].click().run()
    assert not state.exception
    assert state.dataframe[0].value.iloc[0]["判断"] == "错误标题"
    assert state.dataframe[0].value.iloc[0]["错误标题分数"] == 1
    assert len(state.dataframe[1].value) == 15


def test_figures_render_from_isolated_files(dashboard):
    from PIL import Image
    from scholar_title.figures import generate
    out = generate(dashboard)
    expected = ["class_balance", "title_lengths", "text_features", "official_metrics_scope01",
                "confusion_scope01_01", "roc_pr_scope01_01", "ablation_lexical", "cost_scope01_01"]
    for name in expected:
        with Image.open(out / f"{name}.png") as im:
            assert min(im.size) >= 350
            im.verify()
        assert (out / f"{name}.svg").stat().st_size > 1000
