"""Verify each stored validation prediction and audit the actual learned feature blocks."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scholar_title.data import read_rows,save_json
from scholar_title.evaluation import metrics
from scholar_title.registry import completed,load
from scholar_title.structure import tokens

def main():
    val=read_rows("validation")
    ids=np.array([r["id"] for r in val])
    truth=np.array([r["label"] for r in val])
    results=[]
    sample = np.sort(np.random.default_rng(42).choice(len(val), min(96,len(val)), replace=False))
    sample_titles = [val[i]["title"] for i in sample]
    parity = {}
    for eid,(path,name,seed,family) in completed().items():
        if family=="classic":
            with np.load(path/"validation.npz",allow_pickle=False) as d:
                np.testing.assert_array_equal(d["ids"],ids)
                np.testing.assert_array_equal(d["labels"],truth)
                score=d["scores"]
                pred=d["predictions"]
        else:
            rows=[json.loads(line) for line in (path/"validation_scores.jsonl").read_text().splitlines()]
            np.testing.assert_array_equal([r["id"] for r in rows],ids)
            np.testing.assert_array_equal([r["label"] for r in rows],truth)
            score=np.array([r["score"] for r in rows])
            pred=np.array([r["prediction"] for r in rows])
        adapter = load(eid)
        decisions, _, margins, _, _ = adapter.measured(sample_titles)
        stored = score[sample]
        np.testing.assert_array_equal(decisions, pred[sample], err_msg=eid)
        # Token-length batching and device kernels can differ in the last FP32 digits.
        np.testing.assert_allclose(margins, stored, rtol=1e-4, atol=5e-4, err_msg=eid)
        parity[eid] = dict(max_abs_margin_difference=float(np.abs(margins-stored).max()),
                           label_disagreements=int(np.count_nonzero(decisions != pred[sample])))
        del adapter
        results.append(dict(experiment_id=eid,model_id=name,seed=seed,**metrics(truth,pred,score)))
    save_json("results/metrics/validation_inference_parity.json",
              dict(seed=42, validation_sample_ids=ids[sample].tolist(), experiments=parity))
    pd.DataFrame(results).to_csv("results/metrics/validation.csv",index=False)
    if "classic_M8_s42" in completed():
        model=load("classic_M8_s42").raw
        sample=[r["title"] for r in val[:256]]
        f=model._raw_dense(sample)
        dimension=model.vectors_.vector_size
        assert f.shape==(len(sample),4*dimension+15)
        def oov(rows):
            total=out=all_oov=some_oov=0
            for r in rows:
                words=tokens(r["title"])
                n=sum(w not in model.vectors_ for w in words)
                total+=len(words);out+=n
                some_oov+=n>0
                all_oov+=bool(words) and n==len(words)
            return dict(tokens=total,oov_tokens=out,rate=out/total,all_oov=all_oov,some_oov=some_oov,titles=len(rows))
        save_json("results/metrics/word2vec_audit.json",dict(vocabulary=len(model.vectors_),dimension=dimension,full_width=f.shape[1],
                  train=oov(read_rows("train")),validation=oov(val),nonzero_weighted_rows=int(np.any(f[:,3*dimension:4*dimension],axis=1).sum()),
                  weighted_differs_from_mean=int(np.any(abs(f[:,:dimension]-f[:,3*dimension:4*dimension])>1e-6,axis=1).sum()),
                  sampled_ids=ids[:256].tolist()))
    print(len(results),"validation runs")
if __name__=="__main__":main()
