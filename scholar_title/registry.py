"""Restore trained pipelines and apply the same empty-input policy everywhere."""
from pathlib import Path
import json
import time
import joblib
import numpy as np

def completed():
    entries = {}
    for path in sorted(Path("runs").glob("*/meta.json")):
        m = json.loads(path.read_text())
        entries[m["experiment_id"]] = (path.parent, m["model"], m["seed"], "classic")
    for path in sorted(Path("runs").glob("*/*/completion.json")):
        m = json.loads((path.parent/"config.json").read_text())
        eid = f"deep_{m['model']}_s{m['seed']}"
        entries[eid] = (path.parent, m["model"], m["seed"], "deep")
    return entries

class Adapter:
    def __init__(self, path, family):
        self.family = family
        if family=="classic":
            self.raw=joblib.load(path/"model.joblib")
        else:
            from .deep import Predictor
            self.raw=Predictor(path)

    def features(self, titles):
        if self.family=="classic":
            return self.raw.features(titles)
        raw=self.raw
        h=raw.embeddings(titles,methods=(raw.method,))[-1,raw.method]
        if raw.mode=="svm":
            return raw.svm[0].transform(h)
        if raw.mode=="linear":
            return h
        from .structure import structure_features
        fmt=raw.scaler.transform(structure_features(titles))
        if raw.mode=="zero":
            fmt=np.zeros_like(fmt)
        return np.concatenate([h,fmt],axis=1)

    def _classify(self, features):
        if self.family=="classic":
            from .classic import HandNB
            from sklearn.naive_bayes import MultinomialNB
            if self.raw.model=="M0":
                return np.full(features.shape[0],self.raw.margin_)
            head=self.raw.head_
            if isinstance(head,(HandNB,MultinomialNB)):
                log=head.joint(features) if isinstance(head,HandNB) else head.predict_log_proba(features)
                return log[:,1]-log[:,0]
            return head.decision_function(features)
        if self.raw.mode=="svm":
            return self.raw.svm[-1].decision_function(features)
        import torch
        with torch.inference_mode():
            h=torch.as_tensor(features,dtype=torch.float32,device=self.raw.cfg["device"])
            logits=self.raw.net.head(h)
            return (logits[:,1]-logits[:,0]).cpu().numpy()

    def measured(self,titles):
        titles=list(titles)
        valid=[i for i,t in enumerate(titles) if t.strip()]
        margins=np.full(len(titles),np.nan)
        tf=th=0.
        if valid:
            start=time.perf_counter()
            features=self.features([titles[i] for i in valid])
            tf=time.perf_counter()-start
            start=time.perf_counter()
            margins[valid]=self._classify(features)
            th=time.perf_counter()-start
            if not np.isfinite(margins[valid]).all():
                raise FloatingPointError("Nonfinite model output")
        scores=np.ones(len(titles))
        scores[valid]=(2/np.pi)*np.arctan(margins[valid])
        labels=np.ones(len(titles),dtype=int)
        labels[valid]=(margins[valid]>=0 if self.family=="deep" else margins[valid]>0)
        return labels,scores,margins,tf,th
    def predict_scores(self,titles):
        return self.measured(titles)[:2]

def load(experiment_id):
    path,_,_,family=completed()[experiment_id]
    return Adapter(path,family)
