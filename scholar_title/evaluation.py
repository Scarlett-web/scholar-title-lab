"""Unified metric definition. Rows = truth, columns = prediction, ordered correct/wrong."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score)

def metrics(y, pred, score, total=None):
    y, pred, score = map(np.asarray, (y,pred,score))
    if len(y) == 0 or not (len(y)==len(pred)==len(score)) or not np.isfinite(score).all():
        raise ValueError("Empty, unaligned or nonfinite predictions")
    if not (np.isin(y,[0,1]).all() and np.isin(pred,[0,1]).all()):
        raise ValueError("Unknown label")
    p,r,f,n = precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel().tolist()
    return dict(n=len(y),coverage=len(y)/(len(y) if total is None else total),
                accuracy=accuracy_score(y,pred),wrong_precision=float(p[1]),wrong_recall=float(r[1]),wrong_f1=float(f[1]),
                correct_precision=float(p[0]),correct_recall=float(r[0]),correct_f1=float(f[0]),macro_f1=float(f.mean()),
                micro_f1=f1_score(y,pred,average="micro"),weighted_f1=float(np.average(f,weights=n)),
                balanced_accuracy=balanced_accuracy_score(y,pred),tn=tn,fp=fp,fn=fn,tp=tp,
                roc_auc=roc_auc_score(y,score) if np.unique(y).size==2 else None,
                average_precision=average_precision_score(y,score) if np.unique(y).size==2 else None)

