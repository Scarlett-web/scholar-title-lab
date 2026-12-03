"""Fetch only verified files listed by the official model publisher. Run from project root."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

MODELS = {"bert": "google-bert/bert-base-uncased", "scibert": "allenai/scibert_scivocab_uncased"}

def curl(url, dest):
    subprocess.run(["curl", "-fLsS", "--retry", "3", "--connect-timeout", "20",
                    "--speed-limit", "1000", "--speed-time", "90", "-o", str(dest), url], check=True)

def digest(path, item):
    if "lfs" in item:
        h = hashlib.sha256()
    else:
        h = hashlib.sha1(f"blob {item['size']}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()

def fetch(key):
    repo = MODELS[key]
    dest = Path("cache/models") / key
    dest.mkdir(exist_ok=True, parents=True)
    manifest = dest / "source.json"
    pin = Path("configs") / f"{key}-revision.json"
    pinned = json.loads(pin.read_text()) if pin.exists() else None
    if pinned is not None and pinned["repo"] != repo:
        raise ValueError(f"Model pin belongs to a different repository: {pin}")
    if pinned is not None and manifest.is_file() and json.loads(manifest.read_text()) == pinned:
        for name, record in pinned["files"].items():
            target = dest / name
            metadata = {"size": record["size"]}
            if len(record["digest"]) == 64:
                metadata["lfs"] = True
            if not target.is_file() or target.stat().st_size != record["size"] or digest(target, metadata) != record["digest"]:
                break
        else:
            print(f"{repo} at {pinned['revision']}: verified all local files")
            return
    revision = pinned["revision"] if pinned is not None else "main"
    curl(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true", dest / "repo.json")
    info = json.loads((dest / "repo.json").read_text())
    files = {d["rfilename"]: d for d in info["siblings"]}
    names = ["README.md", "config.json", "vocab.txt"]
    names += [n for n in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json") if n in files]
    names.append("model.safetensors" if "model.safetensors" in files else "pytorch_model.bin")
    source = {"repo": repo, "revision": info["sha"], "files": {}}
    for name in names:
        item = files[name]
        target = dest / name
        expected = item["lfs"]["sha256"] if "lfs" in item else item["blobId"]
        if not target.exists() or digest(target, item) != expected:
            tmp = dest / (name + ".part")
            url = f"https://huggingface.co/{repo}/resolve/{info['sha']}/{name}?download=true&time={int(time.time())}"
            print("fetch", key, name, item["size"], flush=True)
            curl(url, tmp)
            if digest(tmp, item) != expected:
                raise ValueError(f"Digest mismatch at {name}")
            tmp.replace(target)
        source["files"][name] = {"size": item["size"], "digest": expected}
    manifest.write_text(json.dumps(source, indent=2))
    pin.write_text(json.dumps(source, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    fetch(parser.parse_args().model)
