import json
from pathlib import Path
import numpy as np
import pytest
from scholar_title import data
from scholar_title.evaluation import metrics
from scholar_title.classic import HandNB,ClassicPredictor,train_vectors,pooled
from scholar_title.registry import Adapter,completed,load
from scholar_title.structure import structure_features
from scholar_title.analysis import bootstrap
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

def test_source_rows_and_label_mapping():
    read=data.official()
    assert len(read)==1000 and len({r["id"] for r in read})==1000
    assert all(r["label"]=={"Y":0,"N":1}[r["raw_label"]] for r in read)
    assert sum(not r["title"].strip() for r in read)==24
    assert all(r["label"]==1 for r in read if not r["title"].strip())
    example=next(r for r in read if "Call for Papers" in r["title"] and "Fragments" in r["title"])
    assert example["label"]==1 and "Social Life of Routers" in example["reference_title"]
    assert len(data.source_rows())==236158

def test_split_hashes_and_groups():
    index=json.loads(Path("data/splits/identity.json").read_text())
    assert all(data.fingerprint(path)==digest for path,digest in index["hashes"].items())
    t,v=data.read_rows("train"),data.read_rows("validation")
    assert not ({r["group"] for r in t} & {r["group"] for r in v})
    train={s for r in t for s in data.signatures(data.key(r["title"]))}
    assert not any(s in train for r in v for s in data.signatures(data.key(r["title"])))
    manifest=[json.loads(line) for line in Path("data/splits/manifest.jsonl").read_text().splitlines()]
    assert len(manifest)==236158 and len({r["id"] for r in manifest})==len(manifest)
    assert sum(r["reason"]=="keep" for r in manifest)==len(t)+len(v)
    assert data.key("Examining  X-Ray: Genomes")==data.key("examining x ray genomes")
    assert {r["reason"] for r in manifest}>={"duplicate","conflict","empty"}

def test_leakage_and_nb_real_probabilities():
    rows=data.read_rows("train")[::41]
    train=[r["title"] for r in rows];y=[r["label"] for r in rows]
    vec=CountVectorizer().fit(train)
    x=vec.transform(train);z=vec.transform(["unobservedqjkwz","signal processing"])
    ours=HandNB(.3).fit(x,y)
    np.testing.assert_allclose(ours.predict_proba(z),MultinomialNB(alpha=.3).fit(x,y).predict_proba(z))
    model=ClassicPredictor("M2").fit(train,y)
    before=dict(model.vectorizer_.vocabulary_)
    model.features(["unobservedqjkwz"])
    assert before==model.vectorizer_.vocabulary_ and "unobservedqjkwz" not in before

def test_weighted_block_effect_and_correct_dimensions():
    titles=["alpha beta beta", "alpha gamma", "alpha gamma", "alpha delta","delta gamma"]
    bank=train_vectors(titles,42,8)
    raw=pooled(titles,*bank,("mean","max","min","weighted"))
    assert raw.shape==(5,32) and not np.allclose(raw[0,:8],raw[0,-8:])
    ix=bank[0].key_to_index
    terms=np.array([ix[w] for w in ("alpha","beta","beta")])
    np.testing.assert_allclose(raw[0,-8:],np.average(bank[0].vectors[terms],axis=0,weights=bank[1][terms]))
    model=ClassicPredictor("M8",dimension=8).fit(titles,[0,0,1,1,0],bank)
    full=model._raw_dense(titles)
    np.testing.assert_array_equal(full[:,:32],raw)
    np.testing.assert_array_equal(full[:,32:],structure_features(titles))
    assert not np.any(pooled(["unseenword"],*bank,("mean","weighted")))
    assert np.isfinite(model.features(["unseenword"])).all()

def test_metrics_and_paired_bootstrap():
    g=[0,0,1,1,1];p=[0,1,0,1,1];s=[-.3,.3,-.1,.5,.9]
    m=metrics(g,p,s,total=6)
    assert [m[k] for k in ("tn","fp","fn","tp")]==[1,1,1,2]
    assert m["micro_f1"]==m["accuracy"]==.6
    assert m["wrong_f1"]==pytest.approx(2/3) and m["coverage"]==5/6
    a,b=bootstrap(np.asarray(g),np.asarray(p),np.asarray(p),1,42)
    np.testing.assert_array_equal(a,b)

def test_live_adapter_empty_and_real_head():
    x=load("classic_M1_s42")
    examples=["", " \t", "Distributed graph algorithms"]
    pred,score,raw,_,_=x.measured(examples)
    assert list(pred[:2])==[1,1] and list(score[:2])==[1,1]
    assert np.isnan(raw[:2]).all() and raw[2]==pytest.approx(x.raw.predict_scores(examples[2:])[0])
    other=x.predict_scores(examples[2:]);assert score[2]==other[1][0]

