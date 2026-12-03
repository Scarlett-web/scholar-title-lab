"""Compare fixed BERT/SciBERT predictions across tokenizer-fragmentation groups."""
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from scholar_title.analysis import read_predictions
from scholar_title.evaluation import metrics


MODELS = ("M9", "M10", "M11", "M12", "M13", "M14")


def domain_tables(official, predictions, tokenizers):
    """Use identical labeled, nonempty official sample IDs for all model cohorts."""
    selected = official[(official.seed == 42) & (official.train_scope == "full")]
    selected = selected[selected.model_id.isin(MODELS)].set_index("model_id")
    if not selected.index.is_unique or set(selected.index) != set(MODELS):
        raise ValueError("Expected one frozen full-data row per domain model")
    data = {}
    for name in MODELS:
        records = read_predictions(predictions, selected.loc[name].to_dict())
        data[name] = {sid: values for sid, values in records.items() if values[2].strip()}
    anchor = data[MODELS[0]]
    ids = sorted(anchor)
    tokens = pd.DataFrame({"id": ids, "title": [anchor[sid][2] for sid in ids]}).set_index("id")
    for name, tokenizer in tokenizers.items():
        tokens[name] = tokenizer(tokens.title.tolist(), return_length=True,
                                 add_special_tokens=False, truncation=False)["length"]
    tokens["cohort"] = ["scibert_shorter" if sci < bert else "bert_shorter" if bert < sci else "equal"
                        for sci, bert in zip(tokens.scibert, tokens.bert, strict=True)]
    cohort_metrics = []
    for name, records in data.items():
        if records.keys() != anchor.keys() or any(
            (records[i][0], records[i][2]) != (anchor[i][0], anchor[i][2]) for i in ids
        ):
            raise ValueError(f"Differing tokenizer-cohort sample IDs, labels or titles for {name}")
        for cohort, group in tokens.groupby("cohort"):
            sample = [records[i] for i in group.index]
            labels = [r[0] for r in sample]
            calculated = metrics(labels, [r[1] for r in sample], [r[3] for r in sample],
                                 total=len(ids))
            cohort_metrics.append(dict(model_id=name, cohort=cohort, wrong=sum(labels), **calculated))
    return pd.DataFrame(cohort_metrics), tokens


def main():
    root = Path("results")
    official = pd.read_csv(root / "metrics/official.csv")
    tokenizers = {name: AutoTokenizer.from_pretrained(Path("cache/models") / name, local_files_only=True)
                  for name in ("bert", "scibert")}
    cohorts, tokens = domain_tables(official, root / "predictions", tokenizers)
    cohorts.to_csv(root / "metrics/domain_cohorts.csv", index=False)
    tokens.to_csv(root / "metrics/tokenizer_comparison.csv")


if __name__ == "__main__":
    main()
