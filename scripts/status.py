"""Show completed experiments, running workers and their latest saved progress."""
import json
from datetime import datetime
from pathlib import Path

import psutil

from scholar_title.registry import completed
from scripts.pipeline import DEEP


def workers():
    root = Path.cwd().resolve()
    for process in psutil.process_iter(["pid", "cmdline"]):
        args = process.info["cmdline"] or []
        if "-m" not in args:
            continue
        index = args.index("-m")
        if args[index + 1:index + 2] != ["scholar_title.deep"] or len(args) <= index + 2:
            continue
        try:
            if Path(process.cwd()).resolve() == root:
                yield args[index + 2], process.pid
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue


def snapshot():
    live = dict(workers())
    lines = [f"# 运行状态 · {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}", "",
             f"已完成并保存模型的实验 {len(completed())} 个。", "",
             "|模型|本次核查|", "|---|---|"]
    for model in DEEP:
        run = Path("runs") / model / "42"
        if (run / "completion.json").exists():
            best = json.loads((run / "best.json").read_text())
            status = f"已完成，验证 Macro-F1 {best['macro_f1']:.4f}"
        elif model in live:
            log = Path("logs") / f"deep-{model}.log"
            recent = log.read_text(errors="replace").splitlines() if log.exists() else []
            last = recent[-1] if recent and recent[-1].startswith("epoch=") else "读取数据、提取特征或验证中"
            status = f"运行中，PID {live[model]}。{last}"
        elif (run / "last.pt").exists():
            history = json.loads((run / "history.json").read_text())
            status = f"可恢复，最近保存第 {history[-1]['epoch']} 轮，未发现训练进程"
        else:
            status = "等待训练"
        lines.append(f"|{model}|{status}|")
    if Path("results/metrics/official.csv").exists():
        stage = "正式指标已生成"
    elif Path("configs/frozen.json").exists():
        stage = "模型已冻结，等待生成正式指标"
    else:
        stage = "等待矩阵冻结与统一评估"
    lines.extend(["", stage + "。"])
    return "\n".join(lines)


if __name__ == "__main__":
    print(snapshot())
