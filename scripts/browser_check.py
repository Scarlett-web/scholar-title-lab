"""Exercise the local Streamlit app in real Chrome and check its downloaded data."""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from playwright.sync_api import TimeoutError as BrowserTimeout
from playwright.sync_api import expect, sync_playwright

from scholar_title import registry

TITLE = "Learning to Rank for Information Retrieval"
ROOT = Path(__file__).resolve().parents[1]


def choose(page, label, value):
    # A preceding Streamlit rerun may close an open menu before its option is clicked.
    box = page.get_by_role("combobox", name=label, exact=True)
    option = page.get_by_role("option", name=value, exact=True)
    for attempt in range(3):
        if not option.is_visible():
            box.click()
        if not option.is_visible() and box.is_editable():
            box.fill(value)
        try:
            option.click(timeout=4000)
            return
        except BrowserTimeout:
            if attempt == 2:
                raise
            box.press("Escape")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8512")
    parser.add_argument("--chrome", default="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    parser.add_argument("--development", action="store_true", help="Check development pages without opening official data")
    args = parser.parse_args()
    if urlparse(args.url).hostname not in ("127.0.0.1", "localhost", "::1"):
        parser.error("Use a local Streamlit service")
    output = ROOT / "results/interactive"
    if args.development:
        output /= "development"
    elif not (ROOT / "configs/frozen.json").is_file() or not (ROOT / "results/embeddings/manifest.json").is_file():
        parser.error("Formal browser checks require frozen metrics and the completed embedding manifest")
    output.mkdir(parents=True, exist_ok=True)
    evidence = []
    errors = []
    with sync_playwright() as client:
        browser = client.chromium.launch(executable_path=args.chrome, headless=True,
                                         args=["--disable-background-networking"])
        page = browser.new_page(viewport={"width": 1460, "height": 960})
        page.set_default_timeout(60000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.url)
        charts = page.locator('[data-testid="stPlotlyChart"]')

        def checked(name, locator):
            locator.wait_for()
            page.get_by_role("button", name="Stop", exact=True).wait_for(state="hidden")
            assert page.locator('[data-testid="stException"]').count() == 0
            assert not errors, errors
            filename = f"{len(evidence) + 1:02d}.png"
            page.screenshot(path=output / filename)
            evidence.append({"check": name, "screenshot": filename})
            print(name, flush=True)

        def navigate(name):
            page.locator('[data-testid="stSidebar"]').get_by_text(name, exact=True).click()
            page.get_by_role("heading", name=name, exact=True).wait_for()

        def export_table(button="下载 CSV"):
            if button == "下载 CSV":
                page.get_by_text("准备下载当前筛选结果", exact=True).click()
            with page.expect_download() as result:
                page.get_by_role("button", name=button, exact=True).click()
            return pd.read_csv(result.value.path(), keep_default_na=False)

        page.get_by_role("heading", name="验证集表现" if args.development else "错误标题识别效果").wait_for()
        checked("研究概览与模型数据", charts.first.locator(".barlayer").first)
        navigate("数据浏览")
        if args.development:
            choose(page, "数据来源", "验证划分")
            search = page.get_by_role("textbox", name="搜索标题")
            search.fill("information retrieval")
            search.press("Enter")
            expected = pd.read_json(ROOT / "data/processed/validation.jsonl", lines=True, dtype=False)
            expected = expected[expected.title.str.contains("information retrieval", case=False, regex=False)]
        else:
            choose(page, "记录特征", "空白标题")
            expected = pd.read_json(ROOT / "data/processed/test.jsonl", lines=True, dtype=False)
            expected = expected[expected.title.str.strip().eq("")]
        page.get_by_text(re.compile(rf"共 {len(expected):,} 条，当前显示")).wait_for()
        result = export_table()
        assert set(result.id) == set(expected.id) and len(result) == len(expected)
        checked("数据筛选与完整 CSV 下载", page.locator('[data-testid="stDataFrame"]'))

        if not args.development:
            navigate("模型比较")
            choose(page, "评估样本", "排除与开发集重叠")
            choose(page, "查看单个实验", "classic_M2_s42")
            page.get_by_text("Precision–Recall", exact=True).click()
            choose(page, "实验明细", "消融比较")
            choose(page, "消融主题", "B · NB 与 SVM")
            source = pd.read_csv(ROOT / "results/metrics/strict.csv")
            result = export_table().set_index("experiment_id")
            selected = source[source.model_id.isin(["M2", "M5"]) & source.seed.eq(42)].set_index("experiment_id")
            assert set(result.index) == set(selected.index)
            np.testing.assert_allclose(result.n, selected.loc[result.index, "n"])
            np.testing.assert_allclose(result.wrong_f1, selected.loc[result.index, "wrong_f1"])
            charts.nth(1).scroll_into_view_if_needed()
            checked("严格口径消融、PR 曲线与混淆矩阵", charts.nth(2))

            navigate("表示空间")
            manifest = json.loads((ROOT / "results/embeddings/manifest.json").read_text())
            view = "M11_layer_12"
            choose(page, "模型与投影", view)
            page.get_by_text("只看误分类", exact=True).click()
            coords = pd.read_csv(ROOT / "results/embeddings" / manifest["views"][view]["csv"])
            miss = coords[~coords.correct]
            page.get_by_text(re.compile(rf"当前 {len(miss):,} 个样本")).wait_for()
            if len(miss):
                # Scatter marker is positioned by the real projected coordinates.
                point = page.locator(".scatterlayer .point").first
                point.hover(force=True)
                expect(page.locator(".hoverlayer .hovertext").first).to_contain_text("样本 ID")
            checked("第 12 层投影、误判筛选及悬停详情", charts.first)

            navigate("错误分析")
            choose(page, "实验", "classic_M2_s42")
            choose(page, "对照实验", "deep_M11_s42")
            page.get_by_text("仅显示模型分歧", exact=True).click()
            page.get_by_text("漏检错误标题", exact=True).click()
            left = pd.read_json(ROOT / "results/predictions/classic_M2_s42.jsonl", lines=True, dtype=False)
            right = pd.read_json(ROOT / "results/predictions/deep_M11_s42.jsonl", lines=True, dtype=False)
            merged = left.merge(right[["sample_id", "prediction"]], on="sample_id", suffixes=("", "_other"))
            expected = merged[merged.label.eq(1) & merged.prediction.eq(0) & merged.prediction_other.eq(1)]
            page.get_by_text(re.compile(rf"共 {len(expected):,} 条[。，]")).wait_for()
            if len(expected):
                result = export_table()
                assert result.score.is_monotonic_decreasing and set(result.sample_id) == set(expected.sample_id)
            checked("错误标题漏检、模型分歧与分数排序", page.locator('[data-testid="stDataFrame"]'))

        navigate("实时预测")
        box = page.get_by_role("textbox", name="机器提取的标题")
        box.fill(TITLE)
        page.get_by_role("button", name="运行预测", exact=True).click()
        page.get_by_text(f"输入标题 · {TITLE}", exact=True).wait_for()
        result = export_table("下载本次预测").set_index("实验")
        available = registry.completed()
        expected_ids = {e for e in ("classic_M2_s42", "classic_M8_s42", "deep_M11_s42") if e in available}
        assert set(result.index) == expected_ids
        pred, score = registry.load("classic_M2_s42").predict_scores([TITLE])
        assert result.loc["classic_M2_s42", "判断"] == ("错误标题" if pred[0] else "正确标题")
        np.testing.assert_allclose(result.loc["classic_M2_s42", "错误标题分数"], score[0])
        assert (result["推理毫秒"] >= 0).all()
        checked("本地模型推理、分歧与格式特征", page.get_by_role("heading", name="标题格式特征"))
        box.fill("  ")
        page.get_by_role("button", name="运行预测", exact=True).click()
        page.get_by_text("空白输入 · 统一规则判为错误标题", exact=True).wait_for()
        empty = export_table("下载本次预测")
        assert set(empty["实验"]) == expected_ids
        assert empty["判断"].eq("错误标题").all() and empty["错误标题分数"].eq(1).all()
        checked("空白输入全部判错并赋 1", page.get_by_role("heading", name="模型判断一致"))
        browser.close()
    (output / "browser_checks.json").write_text(json.dumps(
        {"utc": datetime.now(timezone.utc).isoformat(), "scope": "development" if args.development else "official",
         "browser": "Chrome / Playwright", "checks": evidence}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
