"""Profile original and derived records without passing audit fields to a classifier."""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from scholar_title.data import read_rows, save_json, source_rows, key
from scholar_title.structure import tokens
from scripts.environment import main as record_environment

def percentiles(values):
    q=[0,25,50,75,95,99,100]
    return {str(int(k)):float(v) for k,v in zip(q,np.percentile(values,q))}

def profile(rows, vocab):
    titles = [r["title"] for r in rows]
    lengths = [len(t) for t in titles]
    words = [tokens(t) for t in titles]
    freq = Counter(w for t in words for w in t)
    allwords=sum(freq.values())
    bases=[key(t) for t in titles]
    n=len(rows)
    return dict(n=n, by_label=dict(Counter(str(r["label"]) for r in rows)), empty=sum(not t.strip() for t in titles),
                missing_labels=sum(r["label"] is None for r in rows),raw_duplicate_excess=n-len(set(titles)),
                normalized_duplicate_excess=n-len(set(bases)),length=percentiles(lengths),words=percentiles(list(map(len,words))),
                vocabulary=len(freq),hapax_types=sum(v==1 for v in freq.values()),tokens=allwords,
                oov_tokens=sum(cnt for tok,cnt in freq.items() if tok not in vocab),
                all_oov_nonempty=sum(bool(ts) and all(w not in vocab for w in ts) for ts in words),
                has_digit=sum(bool(re.search(r"\d",t)) for t in titles),
                has_upper=sum(any(c.isupper() for c in t) for t in titles),
                has_punctuation=sum(any(unicodedata.category(c).startswith("P") for c in t) for t in titles),
                has_nonascii=sum(not t.isascii() for t in titles),
                has_control=sum(any(unicodedata.category(c)=="Cc" for c in t) for t in titles),
                has_url=sum(bool(re.search(r"https?://|www\.",t,re.I)) for t in titles),
                has_email=sum(bool(re.search(r"\b[\w.+-]+@[\w.-]+\.\w+",t)) for t in titles))

def main():
    splits={s:read_rows(s) for s in ("train","validation","test")}
    vocab=set(w for r in splits["train"] for w in tokens(r["title"]))
    raw=source_rows()
    summary={s:profile(rows,vocab) for s,rows in splits.items()}
    for name in ("positive","negative"):
        summary[name]=profile([r for r in raw if r["raw_label"]==name],vocab)
    raw_titles={r["title"] for r in raw}
    raw_keys={key(t) for t in raw_titles}
    test=splits["test"]
    overlap={name:sum(r[name] for r in test) for name in ("exact_train","exact_development","canonical_train","near_train","near_development")}
    overlap.update(raw_exact_all=sum(r["title"] in raw_titles for r in test),
                   raw_canonical_nonempty=sum(bool(r["title"].strip()) and key(r["title"]) in raw_keys for r in test))
    for name in ("bert","scibert"):
        tokenizer=AutoTokenizer.from_pretrained("cache/models/"+name,local_files_only=True)
        for split,rows in splits.items():
            lens=[]
            for i in range(0,len(rows),512):
                lens.extend(tokenizer([r["title"] for r in rows[i:i+512]],return_length=True)["length"])
            summary[split][name+"_length"]=percentiles(lens)
            summary[split][name+"_over48"]=sum(v>48 for v in lens)
    info=json.loads(Path("data/splits/identity.json").read_text())
    save_json("results/metrics/data_audit.json",dict(splits=summary,overlap=overlap,identity=info))
    table=pd.DataFrame([{k:v for k,v in data.items() if isinstance(v,int)} for data in summary.values()],index=summary).T.to_markdown()
    tables=[]
    for stat in ("length","words","bert_length","scibert_length"):
        tables.append(f"### {stat}\n\n"+pd.DataFrame({s:d[stat] for s,d in summary.items() if stat in d}).T.to_markdown())
    source_table=pd.DataFrame([dict(path=p,bytes=Path(p).stat().st_size,sha256=h) for p,h in info["hashes"].items()]).to_markdown(index=False)
    Path("docs/data_audit.md").write_text(f"""# 数据审计
两个训练文件各 118,079 个物理行，以严格 GB18030 解码；原文、首尾空白和原行号均可追溯。教师工作簿为 OOXML，第一行是字段名，读取全部物理数据行，包括被 Excel 筛选隐藏的记录。A 列 id 是来源标识，B 列 title given by manchine 是唯一文本输入，C 列 Y/N 是标注，D 列 original title 是人工参照。Y 对应提取正确（内部 0），N 对应提取错误（内部 1）。工作簿中课程示例的 Call for Papers 提取与修正标题及 N 标注相符。测试行键采用工作表物理行号，保留原始 id。
 
## 处理前后与覆盖

训练按规范化键折叠同类重复，移出跨标签冲突组、空白或无字母数字的开发记录；官方保留所有原行。处置计数为 {info['dispositions']}。含冲突的规范化键共 {info['conflicts']} 个（包括空键），不同组分配到不同划分。按种子 42 分层分组五折取第一折作验证，保留开发样本 {sum(summary[s]['n'] for s in ('train','validation')):,}。最长近重复组含 {info['largest_group']} 条。清单位于 data/splits/manifest.jsonl。
 
测试原始 1,000 条，568 条正确、432 条错误，缺标 0。24 条错误标题为空，非空 976 条（568 正确、408 错误）。全流程 1,000/1,000 可评估。重复与格式风险依据相同文本规则识别。测试与实际使用的训练、开发集合重叠见下表。raw_exact_all 含空文本，near_development 用于严格测试。该启发式覆盖规范化相同及较长标题共享首尾截取片段的情形，其他 OCR 编辑或同义改写仍可能漏检。

{pd.Series(overlap,name='条数').to_markdown()}

## 文件、字节数与 SHA-256

{source_table}

## 文本统计

OOV 相对训练划分的全部词项。hapax 是仅出现一次的词型。has_* 计含该模式的标题数量，同一标题可计入多行。

{table}

## 长度分位数

字符按 Unicode 码点、词按小写词元计算。两个 WordPiece 分词器包含特殊 token，均未截断。训练时上限 48 来自训练集分布，验证与官方长度仅用于审计。

"""+ "\n\n".join(tables)+"\n")
    record_environment()

if __name__=="__main__":
    main()
