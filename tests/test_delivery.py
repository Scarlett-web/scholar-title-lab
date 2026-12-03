"""Artifact integration checks activated once the official evaluation has been run."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scholar_title.evaluation import metrics
from scholar_title.registry import load

@pytest.mark.skipif(not Path("results/metrics/official.csv").exists(),reason="Requires the completed frozen evaluation")
def test_all_saved_predictions_recompute_and_match_live():
    official=pd.read_csv("results/metrics/official.csv")
    table=official.set_index("experiment_id")
    assert len(table)==26
    assert {f"M{i}" for i in range(15)}<=set(table.model_id)
    freeze=json.loads(Path("configs/frozen.json").read_text())
    for eid,row in table.iterrows():
        assert eid in freeze["experiments"]
        pred=pd.read_json(f"results/predictions/{eid}.jsonl",lines=True)
        assert pred.sample_id.is_unique and len(pred)==1000
        assert (pred.label==pred.prediction).equals(pred.correct)
        assert (pred.loc[pred.empty_rule,"prediction"]==1).all()
        for metric,value in metrics(pred.label,pred.prediction,pred.score,1000).items():
            assert row[metric]==pytest.approx(value)
        examples=pred.sample(15,random_state=107)
        model=load(eid)
        labels,scores=model.predict_scores(examples.title.tolist())
        np.testing.assert_array_equal(labels,examples.prediction)
        np.testing.assert_allclose(scores,examples.score,atol=5e-4)
        del model
    for scope,n in [("nonempty",976),("strict",806)]:
        assert (pd.read_csv(f"results/metrics/{scope}.csv").n==n).all()

@pytest.mark.skipif(not Path("results/embeddings/manifest.json").exists(),reason="Requires rendered projections")
def test_projection_integrity_and_images():
    from PIL import Image
    out=Path("results/embeddings")
    manifest=json.loads((out/"manifest.json").read_text())
    assert len(manifest["views"])==44
    expected=manifest["test_ids"]
    assert len(expected)==384 and len(set(expected))==384
    for key,meta in manifest["views"].items():
        data=pd.read_csv(out/meta["csv"])
        assert data.id.tolist()[:384]==expected
        assert np.isfinite(data[["x","y","score"]]).all().all()
        assert (data.correct==(data.label==data.prediction)).all()
        assert meta["original_dimensions"]>=meta["reduced_dimensions"]
        if "_layer_" in key:assert 1<=meta["layer"]<=12
    for path in list(out.glob("*.png"))+list(Path("results/figures").glob("*.png")):
        with Image.open(path) as im:
            im.verify()
        assert path.with_suffix(".svg").stat().st_size>1000

def test_plot_class_direction(tmp_path):
    from scholar_title.figures import binary
    np.testing.assert_array_equal(binary(pd.Series(["Y","N",0,1])),[0,1,0,1])
    from scholar_title.embeddings import project
    from scipy.sparse import csr_matrix
    x=csr_matrix(np.random.default_rng(42).normal(size=(40,80)))
    coords,meta=project(x,42)
    assert coords.shape==(40,2) and meta["original_dimensions"]==80
    assert np.isfinite(coords).all()

