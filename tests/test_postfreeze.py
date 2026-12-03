"""Synthetic fixtures for the formal protocol and post-freeze analysis."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from scholar_title import analysis, official
from scholar_title.classic import ClassicPredictor
from scholar_title.data import fingerprint, save_json, write_rows
from scholar_title.embeddings import choose_runs, prediction_rows, MODELS as PROJECTION_MODELS
from scripts.domain_analysis import MODELS as DOMAIN_MODELS, domain_tables


class Probe:
    def predict_scores(self, titles):
        prediction = np.array([int("..." in title or title.strip() == "") for title in titles])
        return prediction, np.where(prediction, 0.7, -0.3)


def synthetic_run(root, monkeypatch):
    monkeypatch.chdir(root)
    path = Path("runs/small")
    path.mkdir(parents=True)
    model = ClassicPredictor("M1").fit(
        ["graph networks", "graph methods", "page marks", "page two"], [0, 0, 1, 1],
    )
    joblib.dump(model, path / "model.joblib")
    save_json(path / "meta.json", {"fit_seconds": 2, "embedding_seconds": 0, "n_train": 4})
    entry = dict(folder=str(path), seed=42, model_id="M1", threshold=0, wrong_on_tie=False,
                 family="classic", files={str(p): fingerprint(p) for p in path.iterdir()})
    data = Path("data/processed/test.jsonl")
    data.parent.mkdir(parents=True)
    samples = [("correct", "graph methods", 0, "Y", True), ("wrong", "page marks", 1, "N", False),
               ("missing-title", " \t", 1, "N", False), ("missing-label", "unknown", None, None, False)]
    write_rows(data, [dict(id=sid, title=t, label=y, raw_label=raw, source_id=i, near_development=near)
                      for i, (sid, t, y, raw, near) in enumerate(samples)])
    source = Path("dummy_inference.py")
    source.write_text("value = 1\n")
    monkeypatch.setattr(official, "INFERENCE_SOURCE", [str(source)])
    save_json(official.FREEZE, {"data": {"hashes": {str(data): fingerprint(data)}}, "pretrained": {},
                                "experiments": {"classic_M1_s42": entry},
                                "code": {str(source): fingerprint(source)}})
    return data


def test_official_run_recompute_and_identity(tmp_path, monkeypatch):
    data = synthetic_run(tmp_path, monkeypatch)
    official.run()
    output = Path("results/predictions/classic_M1_s42.jsonl")
    rows = list(analysis.json_rows(output))
    assert len(rows) == 4
    assert rows[2]["prediction"] == 1 and rows[2]["score"] == 1 and rows[2]["raw_margin"] is None
    assert rows[3]["correct"] is None
    assert [pd.read_csv(f"results/metrics/{name}.csv").iloc[0].n
            for name in ("official", "nonempty", "strict")] == [3, 2, 2]
    original = Path("results/metrics/official.csv").read_bytes()
    official.run()
    assert Path("results/metrics/official.csv").read_bytes() == original
    processed = read_predictions_for_test(output)
    assert set(processed) == {"correct", "wrong", "missing-title"}
    Path("dummy_inference.py").write_text("value = 2\n")
    with pytest.raises(ValueError, match="Inference source"):
        official.run()
    data.write_text(data.read_text() + "\n")
    with pytest.raises(ValueError, match="Official data changed"):
        official.recompute()


def read_predictions_for_test(path):
    return analysis.read_predictions(path.parent, {"experiment_id": path.stem})


@pytest.mark.parametrize("field,value", [("empty_rule", False), ("prediction", 0),
                                          ("raw_margin", 0.2), ("score", 0.99),
                                          ("checkpoint_id", "other")])
def test_recompute_rejects_inconsistent_empty_evidence(tmp_path, monkeypatch, field, value):
    synthetic_run(tmp_path, monkeypatch)
    official.run()
    path = Path("results/predictions/classic_M1_s42.jsonl")
    rows = list(analysis.json_rows(path))
    rows[2][field] = value
    write_rows(path, rows)
    log = Path("results/logs/classic_M1_s42.json")
    timing = json.loads(log.read_text())
    save_json(log, {**timing, "prediction_hash": fingerprint(path)})
    with pytest.raises(ValueError):
        official.recompute()


def test_missing_label_and_pair_completeness(tmp_path):
    path = tmp_path / "draws.jsonl"
    write_rows(path, [dict(sample_id="a", label=0, title="A", prediction=1, score=.2),
                      dict(sample_id="b", label=None, title="B", prediction=0, score=-.1)])
    assert list(read_predictions_for_test(path)) == ["a"]
    invalid = dict(sample_id="b", label=-1, title="B", prediction=0, score=-.1)
    write_rows(path, [invalid, invalid])
    with pytest.raises(ValueError, match="Invalid or repeated"):
        read_predictions_for_test(path)
    with pytest.raises(ValueError, match="different sample ID sets"):
        analysis.aligned({"a": (0, 1, "A", .1)}, {"b": (0, 0, "B", -.1)})
    y = np.array([0, 1, 1, 0])
    bad, good = analysis.bootstrap(y, 1 - y, y, 1, "tiny")
    assert (good == 1).all() and (bad == 0).all()


def test_perturbation_counts_from_per_title_predictions(tmp_path):
    sample = [("a", "A long title", 0), ("b", "page ...", 1), ("c", "Other example", 1)]
    output = tmp_path / "tiny.jsonl"
    write_rows(output, analysis.perturbation_records({"experiment_id": "tiny"}, sample, lambda _: Probe()))
    rows = list(analysis.json_rows(output))
    assert len(rows) == len(sample) * len(analysis.perturbations())
    assert all(row["label"] == row["perturbed_label"] for row in rows if row["label_assumption"] == "preserved")
    assert all(row["perturbed_label"] is None for row in rows if row["label_assumption"] == "uncertain")
    summary = {r["perturbation"]: r for r in analysis.summarize_perturbations(output)}
    punct = summary["append_punctuation"]
    assert (punct["n_total"], punct["n_changed"], punct["flips"]) == (3, 3, 2)
    assert punct["flip_rate_changed"] == pytest.approx(2 / 3)
    assert punct["perturbed_wrong_f1"] == ""
    assert summary["surround_spaces"]["baseline_wrong_f1"] == pytest.approx(2 / 3)
    assert summary["nfc"]["n_changed"] == 0 and summary["nfc"]["flip_rate_changed"] == ""


def test_classifier_annotations_use_published_official_scores(tmp_path):
    meta = dict(model_id="M1", experiment_id="tiny")
    path = tmp_path / "tiny.jsonl"
    write_rows(path, [dict(sample_id="test-a", label=1, title="page", prediction=1, score=0.84)])
    rows = [dict(id="test-a", title="page", label=1, split="test"),
            dict(id="train-b", title="example", label=0, split="train")]
    annotated = prediction_rows(Probe(), rows, meta, tmp_path)
    assert [row["score"] for row in annotated] == [.84, -.3]
    assert all(row["correct"] for row in annotated)
    rows[0]["title"] = "different"
    with pytest.raises(ValueError, match="disagrees with official"):
        prediction_rows(Probe(), rows, meta, tmp_path)


def test_full_projection_run_selected_among_mixed_budgets(tmp_path):
    file = tmp_path / "official.csv"
    pd.DataFrame([dict(model_id=m, experiment_id=f"{m}-{scope}", seed=42, train_scope=scope,
                       threshold=0) for m in PROJECTION_MODELS for scope in ("full", "subset")]).to_csv(file)
    runs = choose_runs(file)
    assert all(r["train_scope"] == "full" for r in runs.values())


def test_domain_cohorts_use_identical_labeled_nonempty_records(tmp_path):
    class Tokenizer:
        def __init__(self, lengths):
            self.lengths = lengths

        def __call__(self, texts, **kwargs):
            assert texts == ["one", "two", "three"]
            return {"length": self.lengths}

    official_rows = []
    for model in DOMAIN_MODELS:
        path = tmp_path / f"{model}.jsonl"
        rows = [dict(sample_id=str(i), label=y, title=t, prediction=1, score=.5)
                for i, (t, y) in enumerate([("one", 1), ("two", 0), ("three", 1),
                                            ("", 1), ("missing", None)])]
        write_rows(path, rows)
        official_rows.append(dict(model_id=model, experiment_id=model, seed=42, train_scope="full",
                                  prediction_hash=fingerprint(path)))
    official_rows = pd.DataFrame(official_rows)
    tokens = {"bert": Tokenizer([1, 4, 2]), "scibert": Tokenizer([2, 1, 2])}
    cohorts, report = domain_tables(official_rows, tmp_path, tokens)
    assert report.cohort.tolist() == ["bert_shorter", "scibert_shorter", "equal"]
    assert (cohorts.groupby("model_id").n.sum() == 3).all()
    assert cohorts.coverage.tolist() == pytest.approx([1 / 3] * len(cohorts))
    write_rows(tmp_path / "M11.jsonl", rows[:-3] + rows[-2:])
    official_rows.loc[official_rows.model_id == "M11", "prediction_hash"] = fingerprint(tmp_path / "M11.jsonl")
    with pytest.raises(ValueError, match="Differing tokenizer-cohort"):
        domain_tables(official_rows, tmp_path, tokens)


def test_statistics_use_registered_paired_predictions_and_validation(tmp_path):
    predictions = tmp_path / "predictions"
    metrics_dir = tmp_path / "metrics"
    predictions.mkdir()
    metrics_dir.mkdir()
    experiments = {"left": dict(model_id="M2", seed=42), "right": dict(model_id="M3", seed=42)}
    freeze_path = tmp_path / "freeze.json"
    save_json(freeze_path, {"experiments": experiments, "comparisons": analysis.PRIMARY,
                            "bootstrap_reps": analysis.REPS, "endpoint": "wrong_f1"})
    table = []
    for eid, entry in experiments.items():
        path = predictions / (eid + ".jsonl")
        write_rows(path, [dict(sample_id=str(i), title=f"title {i}", label=y,
                               prediction=(1-y if eid == "left" else y), score=(.7 if y else -.7))
                          for i, y in enumerate([0, 0, 1, 1])])
        table.append(dict(**entry, experiment_id=eid, train_scope="full", n_train=10,
                          prediction_hash=fingerprint(path), freeze_hash=fingerprint(freeze_path)))
    pd.DataFrame(table).to_csv(metrics_dir / "official.csv", index=False)
    validation = tmp_path / "validation.jsonl"
    write_rows(validation, [dict(id=str(i), title=f"title {i}", label=y) for i, y in enumerate([0, 1])])
    analysis.run(tmp_path, validation, 1, 1, lambda _: Probe(), freeze_path)
    pairs = pd.read_csv(metrics_dir / "paired.csv")
    active = pairs[pairs.status == "computed"].iloc[0]
    assert active.left_only_correct == 0 and active.right_only_correct == 4
    assert active.delta_lo95 == active.delta_hi95 == active.delta_wrong_f1 == 1
    assert active.mcnemar_p == pytest.approx(.125) and active.holm_p == pytest.approx(.75)
    assert len(list((predictions / "robustness").glob("*.jsonl"))) == 2
    with pytest.raises(ValueError, match="exactly the frozen"):
        analysis.verify_registered_results(table[:1], freeze_path)


def test_resumed_training_cost_includes_all_completed_epochs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = Path("cache/models/bert")
    base.mkdir(parents=True)
    (base / "model.safetensors").write_bytes(b"base_")
    (base / "vocab.txt").write_bytes(b"vocab")
    (base / "README.md").write_bytes(b"documentation")
    path = Path("runs/M11/42")
    path.mkdir(parents=True)
    save_json(path / "config.json", dict(model="M11", train_n=10))
    save_json(path / "completion.json", dict(invocation_seconds=4))
    save_json(path / "history.json", [dict(epoch=1, seconds=3), dict(epoch=2, seconds=3)])
    (path / "best.pt").write_bytes(b"checkpoint")
    (path / "structure.joblib").write_bytes(b"scaler")
    costs = official.training_cost(path, "deep")
    assert costs["train_seconds"] == 6 and costs["last_invocation_seconds"] == 4
    assert costs["model_bytes"] == 5 + 5 + 10 + 6


def test_freeze_validates_run_split_and_encoder_and_skips_exploratory_tags(tmp_path, monkeypatch):
    from scholar_title.deep import hash_files

    monkeypatch.chdir(tmp_path)
    hashes, deep_hashes = {}, {}
    for split in ("train", "validation"):
        path = Path("data/processed") / f"{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_rows(path, [dict(id=split, label=1, title="fragment")])
        hashes[str(path)] = fingerprint(path)
        deep_hashes[split + "_sha"] = hash_files([path])
    save_json(Path("data/splits/identity.json"), {"hashes": hashes})
    for name in ("bert", "scibert"):
        base = Path("cache/models") / name
        base.mkdir(parents=True)
        (base / "model.safetensors").write_bytes(name.encode())
    entries = {}
    for name, seed in ({(m, 42) for m in official.MAIN | official.VARIANTS} |
                       {(m, s) for m in ("M6", "M8") for s in (123, 2026)}):
        neural = name in {"M9", "M10", "M11", "M12", "M13", "M14", "M14-frozen", "M14-no-structure"}
        family = "deep" if neural else "classic"
        eid = f"{family}_{name}_s{seed}"
        path = Path("runs") / eid
        path.mkdir(parents=True)
        if neural:
            base = Path("cache/models") / ("scibert" if name in {"M12", "M13"} else "bert")
            save_json(path / "config.json", dict(**deep_hashes, encoder_sha=hash_files(list(base.iterdir()))))
            for file in ("best.json", "history.json", "completion.json", "best.pt"):
                (path / file).write_bytes(b"fixture")
        else:
            save_json(path / "meta.json", {s + "_sha256": hashes[f"data/processed/{s}.jsonl"]
                                           for s in ("train", "validation")})
            (path / "model.joblib").write_bytes(b"fixture")
        entries[eid] = (path, name, seed, family)
    entries["probe_M2_s42"] = (Path("exploratory"), "M2", 42, "classic")
    monkeypatch.setattr(official.registry, "completed", lambda: entries)
    encoder = Path("cache/models/bert/model.safetensors")
    encoder.write_bytes(b"changed")
    with pytest.raises(ValueError, match="different pretrained"):
        official.freeze()
    assert not official.FREEZE.exists()
    encoder.write_bytes(b"bert")
    official.freeze()
    frozen = json.loads(official.FREEZE.read_text())
    assert len(frozen["experiments"]) == 26 and "probe_M2_s42" not in frozen["experiments"]
    assert frozen["experiments"]["deep_M9_s42"]["wrong_on_tie"]
    assert not frozen["experiments"]["classic_M2_s42"]["wrong_on_tie"]
