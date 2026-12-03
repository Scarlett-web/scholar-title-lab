"""Follow the current project's training process and resume the queue if interrupted."""
import subprocess
import time
from datetime import datetime
from pathlib import Path

import psutil
from filelock import FileLock


def active_jobs(root):
    modules = {"scripts.pipeline", "scholar_title.deep", "scholar_title.official",
               "scholar_title.analysis", "scholar_title.embeddings", "scripts.report"}
    for process in psutil.process_iter(["pid", "cmdline"]):
        args = process.info["cmdline"] or []
        if "-m" not in args:
            continue
        i = args.index("-m") + 1
        if i >= len(args) or args[i] not in modules:
            continue
        try:
            if Path(process.cwd()).resolve() == root:
                yield process.pid
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue


def main():
    root = Path(__file__).resolve().parents[1]
    with FileLock(root / "logs" / "supervisor.lock", timeout=0):
        # Wait for surviving workers as well as the driver after a disconnected session.
        while list(active_jobs(root)):
            time.sleep(30)
        if (root / "docs" / "experiment_report.md").exists():
            return
        print(datetime.now().isoformat(), "Resuming the local queue", flush=True)
        subprocess.run(["caffeinate", "-i", str(root / "scripts/local.sh"),
                        "-u", "-m", "scripts.pipeline", "all"], cwd=root, check=True)


if __name__ == "__main__":
    main()
