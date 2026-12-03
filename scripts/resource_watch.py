"""Record actual footprint and progress of project-local deep-model jobs."""
import csv
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import time
import psutil
from scripts.status import snapshot

out=Path("logs/training-resources.csv")
with out.open("a",buffering=1) as stream:
    writer=csv.writer(stream)
    if stream.tell()==0:
        writer.writerow(["utc","pid","model","rss_MiB","available_MiB","swap_used_MiB","disk_free_GiB"])
    while not Path("runs/M14-frozen/42/completion.json").exists():
        for p in psutil.process_iter(["pid","name","cmdline","memory_info"]):
            args=p.info.get("cmdline") or []
            if "scholar_title.deep" not in args or not p.info["name"].lower().startswith("python"):
                continue
            try:
                if Path(p.cwd()).resolve()!=Path.cwd().resolve():
                    continue
                writer.writerow([datetime.now(timezone.utc).isoformat(),p.pid,args[args.index("scholar_title.deep")+1],
                                 round(p.info["memory_info"].rss/2**20),round(psutil.virtual_memory().available/2**20),
                                 round(psutil.swap_memory().used/2**20),round(psutil.disk_usage(".").free/2**30)])
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        current = Path("docs/run_status.md")
        temp = current.with_suffix(".tmp")
        temp.write_text(snapshot() + "\n", encoding="utf8")
        temp.replace(current)
        time.sleep(45)
Path("docs/run_status.md").write_text(snapshot() + "\n", encoding="utf8")
