"""Record local hardware, software and acceleration using system-reported values."""
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch

from scholar_title.data import save_json


def detect():
    cpu = platform.processor() or platform.machine()
    gpus = []
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        profile = subprocess.check_output(["system_profiler", "-json", "SPDisplaysDataType"], text=True)
        for gpu in json.loads(profile)["SPDisplaysDataType"]:
            gpus.append({"name": gpu.get("sppci_model") or gpu["_name"],
                         "cores": gpu.get("sppci_cores"), "metal": gpu.get("spdisplays_mtlgpufamilysupport")})
    elif torch.cuda.is_available():
        gpus = [{"name": torch.cuda.get_device_name(i)} for i in range(torch.cuda.device_count())]
    return dict(utc=datetime.now(timezone.utc).isoformat(), os=platform.platform(), python=platform.python_version(),
                cpu=cpu, cpu_cores=psutil.cpu_count(logical=False), logical_cpu_cores=psutil.cpu_count(),
                memory_GiB=round(psutil.virtual_memory().total/2**30, 2), graphics=gpus,
                torch=str(torch.__version__), mps=torch.backends.mps.is_available(), cuda=torch.cuda.is_available(),
                free_GiB=round(shutil.disk_usage(".").free/2**30, 1))


def main():
    env = detect()
    save_json("results/metrics/environment.json", env)
    gpu = "、".join(g["name"] + (f"（{g['cores']} 核）" if g.get("cores") else "") for g in env["graphics"])
    Path("docs/environment.md").write_text(
        f"# 本机环境\n\n{env['os']}，Python {env['python']}，PyTorch {env['torch']}。\n\n"
        f"|项目|系统探测结果|\n|---|---|\n|CPU|{env['cpu']}，{env['cpu_cores']} 个物理核|\n"
        f"|GPU|{gpu or '未检出 GPU 型号'}|\n|内存|{env['memory_GiB']:g} GiB|\n"
        f"|加速后端|MPS={env['mps']}，CUDA={env['cuda']}|\n"
        f"|项目盘可用空间|{env['free_GiB']} GiB|\n\n"
        "在项目根目录运行 `scripts/local.sh -m scripts.environment` 可重新检测。"
        "训练基准见 [M11 基准](../runs/M11/42/benchmark.json) 和 [训练精度对照](../configs/precision-mps.json)。\n",
        encoding="utf8",
    )
    print(json.dumps(env, ensure_ascii=False))


if __name__ == "__main__":
    main()
