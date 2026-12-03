"""Repeat a full experiment in a fresh project, or rebuild analysis from the freeze."""
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from filelock import FileLock

BASE=Path(__file__).resolve().parents[1]
DEEP=["M9","M10","M11","M12","M13","M14","M14-no-structure","M14-frozen"]

def run(name,args):
    log=Path("logs")/(name+".log")
    with log.open("a",buffering=1) as stream:
        print(datetime.now().isoformat(),"scripts/local.sh",*args,file=stream,flush=True)
        subprocess.run([str(BASE/"scripts/local.sh"),*args],cwd=BASE,stdout=stream,stderr=subprocess.STDOUT,check=True)

def train():
    run("batch-classic",["-m","scripts.classic_train","--seeds","42"])
    run("batch-w2v-seeds",["-m","scripts.classic_train","--seeds","123","2026","--models","M6","M8"])
    for m in DEEP:
        if not (Path("runs")/m/"42/completion.json").exists():
            run("deep-"+m,["-u","-m","scholar_title.deep",m,"--batch","32","--length","48","--epochs","3","--resume"])

def finalize():
    run("dev-summary",["-m","scripts.dev_summary"])
    if not Path("configs/frozen.json").exists():
        run("freeze",["-m","scholar_title.official","freeze"])
    run("official",["-m","scholar_title.official","run"])
    run("statistics",["-m","scholar_title.analysis","--wrong-label","1"])
    run("domain",["-m","scripts.domain_analysis"])
    run("figures",["-m","scholar_title.figures"])
    run("figure-costs",["-m","scripts.plot_costs"])
    run("embeddings",["-m","scholar_title.embeddings","--official","results/metrics/official.csv","--test","data/processed/test.jsonl"])
    run("report",["-m","scripts.report"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["train","finalize","all"])
    phase=p.parse_args().phase
    with FileLock(BASE / "logs/pipeline.lock", timeout=0):
        if phase in ("train","all"):
            train()
        if phase in ("finalize","all"):
            finalize()
