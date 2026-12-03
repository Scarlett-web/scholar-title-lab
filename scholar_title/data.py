"""Trace physical rows and group related training titles before splitting."""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from sklearn.model_selection import StratifiedGroupKFold

PROC = Path("data/processed")
SPLITS = Path("data/splits")
VERSION = "gb18030-group-v1"

def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)

def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)

def read_rows(split):
    with (PROC / f"{split}.jsonl").open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]

def key(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))

def signatures(canonical):
    words = canonical.split()
    yield canonical
    if len(words) >= 8:
        yield " ".join(words[1:])
        yield " ".join(words[:-1])

def source_rows():
    rows = []
    for filename, label in (("positive_trainingSet", 0), ("negative_trainingSet", 1)):
        with (Path("raw") / filename).open(encoding="gb18030", errors="strict", newline="") as file:
            for number, line in enumerate(file, 1):
                rows.append(dict(id=f"{'neg' if label else 'pos'}-{number}", title=line.rstrip("\r\n"),
                                 label=label, raw_label=filename.split("_")[0], source=filename, row=number))
    return rows

def official():
    path = next(Path("raw").glob("*.xlsx"))
    book = load_workbook(path, read_only=True, data_only=True)
    it = iter(book.active.values)
    headers = next(it)
    if headers != ("id", "title given by manchine", "Y/N", "original title"):
        raise ValueError(f"Check workbook layout: {headers}")
    out = []
    for row, (paper, title, flag, original) in enumerate(it, 2):
        if flag not in ("N", "Y", None):
            raise ValueError(f"Unknown label at {row}: {flag}")
        out.append(dict(id=f"test-{row}", source=path.name, row=row, source_id=paper,
                        title="" if title is None else str(title), raw_label=flag,
                        label={"N":1,"Y":0,None:None}[flag], reference_title=original))
    book.close()
    return out

def prepare():
    PROC.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    rows = source_rows()
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[key(row["title"])].append(i)
    kept, dispositions = [], {}
    for canon, indices in groups.items():
        conflict = len({rows[i]["label"] for i in indices}) > 1
        for j,i in enumerate(indices):
            reason = ("empty" if not rows[i]["title"].strip() else "no_word" if not canon else
                      "conflict" if conflict else "duplicate" if j else "keep")
            dispositions[i] = reason
            if reason == "keep":
                kept.append(i)
    parent = {i:i for i in kept}
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i in kept:
        for sig in signatures(key(rows[i]["title"])):
            if sig in seen:
                a, b = root(i), root(seen[sig])
                parent[max(a,b)] = min(a,b)
            else:
                seen[sig] = i
    group_ids = [root(i) for i in kept]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    y = [rows[i]["label"] for i in kept]
    train, val = next(splitter.split(kept, y, group_ids))
    split_indices = {}
    for split, indices in (("train",train),("validation",val)):
        selected = []
        for j in sorted(indices):
            i = kept[j]
            split_indices[i] = split
            selected.append({**rows[i],"group":rows[group_ids[j]]["id"]})
        write_rows(PROC / f"{split}.jsonl", selected)
    test = official()
    train_titles = {rows[kept[j]]["title"] for j in train}
    dev_titles = {rows[i]["title"] for i in kept}
    train_keys = {key(t) for t in train_titles}
    train_sig = {s for c in train_keys for s in signatures(c)}
    for r in test:
        k = key(r["title"])
        r.update(exact_train=r["title"] in train_titles, exact_development=r["title"] in dev_titles,
                 canonical_train=k in train_keys, near_train=any(s in train_sig for s in signatures(k)),
                 near_development=any(s in seen for s in signatures(k)))
    write_rows(PROC / "test.jsonl", test)
    write_rows(SPLITS / "manifest.jsonl", (
        dict(id=r["id"],source=r["source"],row=r["row"],label=r["label"],
             group=rows[root(i)]["id"] if i in parent else None,
             split=split_indices.get(i,"excluded"),reason=dispositions[i])
        for i,r in enumerate(rows)))
    files = [p for folder in ("raw","references") for p in Path(folder).iterdir()
             if p.is_file() and not p.name.startswith(".")]
    save_json(SPLITS / "identity.json",dict(version=VERSION,seed=42,
              hashes={str(p):fingerprint(p) for p in files+sorted(PROC.glob("*.jsonl"))},
              dispositions=Counter(dispositions.values()),n_groups=len(set(group_ids)),
              conflicts=sum(len({rows[i]["label"] for i in v})>1 for v in groups.values()),
              largest_group=max(Counter(group_ids).values())))
    print((SPLITS/"identity.json").read_text())
if __name__ == "__main__":
    prepare()
