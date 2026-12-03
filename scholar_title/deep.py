import argparse
import hashlib
import json
import os
import platform
import random
import re
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch
import transformers
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    "M9": ("bert", "cls", "svm"),
    "M10": ("bert", "mean", "svm"),
    "M11": ("bert", "cls", "linear"),
    "M12": ("scibert", "mean", "svm"),
    "M13": ("scibert", "cls", "linear"),
    "M14": ("bert", "cls", "fusion"),
    "M14-no-structure": ("bert", "cls", "zero"),
    "M14-frozen": ("bert", "cls", "frozen"),
}
from .structure import FEATURE_NAMES as FEATURES, structure_features as structure
from .evaluation import metrics as evaluate
from .decision import binary_labels, title_margins

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def atomic(path, writer):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def json_save(path, obj):
    atomic(path, lambda p: p.write_text(json.dumps(obj, indent=2), encoding="utf8"))


def hash_files(paths):
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(path.name.encode() + b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 << 20), b""):
                h.update(block)
    return h.hexdigest()


def texts(rows):
    return [r["title"] for r in rows]


def labels(rows):
    return binary_labels([r["label"] for r in rows])


def load_encoder(name, device):
    folder = ROOT / "cache" / "models" / name
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model, info = AutoModel.from_pretrained(
        folder, local_files_only=True, add_pooling_layer=False, output_loading_info=True,
    )
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise RuntimeError(f"Incomplete base encoder in {folder}: {info}")
    return tok, model.to(device)


def batch_tokens(tokenizer, titles, length, device):
    toks = tokenizer(
        titles, return_tensors="pt", max_length=length, padding=True,
        truncation=True, return_special_tokens_mask=True,
    )
    special = toks.pop("special_tokens_mask").to(device)
    return {k: v.to(device) for k, v in toks.items()}, special


def pool(hidden, attention, special, method):
    if method == "cls":
        return hidden[:, 0]
    mask = (attention.bool() & ~special.bool()).unsqueeze(-1)
    count = mask.sum(1)
    means = (hidden * mask).sum(1) / count.clamp_min(1)
    return torch.where(count > 0, means, hidden[:, 0])


@torch.inference_mode()
def extract(model, tokenizer, titles, *, layers=(-1,), methods=("cls", "mean"),
            length=64, batch=32, device="cpu"):
    model.eval()
    output = {(layer, method): [] for layer in layers for method in methods}
    order = np.argsort([len(t) for t in titles], kind="stable")
    inverse = np.argsort(order)
    for start in range(0, len(titles), batch):
        tokens, special = batch_tokens(tokenizer, [titles[i] for i in order[start:start+batch]], length, device)
        need_layers = any(layer != -1 for layer in layers)
        result = model(**tokens, output_hidden_states=need_layers)
        for (layer, method), parts in output.items():
            hidden = result.last_hidden_state if layer == -1 else result.hidden_states[layer]
            vector = pool(hidden, tokens["attention_mask"], special, method)
            parts.append(vector.float().cpu().numpy())
    return {key: np.concatenate(parts)[inverse] if parts else
            np.empty((0, model.config.hidden_size), dtype=np.float32)
            for key, parts in output.items()}


class Classifier(nn.Module):
    def __init__(self, encoder, mode, width=128, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.mode = mode
        dim = encoder.config.hidden_size
        if mode == "linear":
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 2))
        else:
            self.head = nn.Sequential(
                nn.Linear(dim + len(FEATURES), width), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(width, 2),
            )
        if mode == "frozen":
            self.encoder.requires_grad_(False)

    def classify(self, hidden, x):
        if self.mode != "linear":
            extra = torch.zeros_like(x) if self.mode == "zero" else x
            hidden = torch.cat((hidden, extra), dim=1)
        return self.head(hidden)

    def forward(self, tokens, x):
        if self.mode == "frozen":
            self.encoder.eval()
        hidden = self.encoder(**tokens).last_hidden_state[:, 0]
        return self.classify(hidden, x)


def neural_batches(net, tok, titles, x, indices, cfg, cached_cls=None):
    for start in range(0, len(indices), cfg["batch"]):
        ids = indices[start:start + cfg["batch"]]
        if cached_cls is None:
            tokens, _ = batch_tokens(tok, [titles[i] for i in ids], cfg["length"], cfg["device"])
        features = torch.as_tensor(x[ids], device=cfg["device"])
        with torch.autocast(device_type=cfg["device"],dtype=torch.bfloat16,enabled=net.training and cfg.get("precision","float32")=="bfloat16"):
            if cached_cls is None:
                logits=net(tokens, features)
            else:
                h=torch.as_tensor(cached_cls[ids],dtype=torch.float32,device=cfg["device"])
                logits=net.classify(h,features)
        yield ids, logits.float()


@torch.inference_mode()
def neural_scores(net, tok, titles, x, cfg, cached_cls=None):
    net.eval()
    scores = []
    for _, logits in neural_batches(net, tok, titles, x, np.arange(len(titles)), cfg, cached_cls):
        scores.append((logits[:, 1] - logits[:, 0]).float().cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def macro(y, score):
    return float(f1_score(y, score >= 0, labels=[0, 1], average="macro", zero_division=0))


def write_scores(out, rows, scores):
    def write(path):
        with path.open("w", encoding="utf8") as f:
            for r, s in zip(rows, scores, strict=True):
                result = {"id": r["id"], "label": int(r["label"]),
                          "score": float(s), "prediction": int(s >= 0)}
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
    atomic(out / "validation_scores.jsonl", write)


def frozen_fit(out, cfg, encoder, tok, train, valid):
    encoder.requires_grad_(False)
    name, method, _ = SPECS[cfg["model"]]
    cache = ROOT / "cache" / "embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    matrices = []
    for split, rows in (("train", train), ("validation", valid)):
        key = f"{name}-{cfg['encoder_sha']}-{cfg[split + '_sha']}-{cfg['length']}-v1"
        path = cache / f"{key}.npz"
        if not path.exists():
            arrays = extract(encoder, tok, texts(rows), length=cfg["length"],
                             batch=cfg["batch"], device=cfg["device"])
            def save(p):
                with p.open("wb") as f:
                    np.savez(f, **{m: arrays[-1, m] for m in ("cls", "mean")})
            atomic(path, save)
        with np.load(path, allow_pickle=False) as data:
            matrices.append(data[method])
    best = -1.0
    history = []
    for c in cfg["svm_c"]:
        model = make_pipeline(
            StandardScaler(), LinearSVC(C=c, dual="auto", max_iter=10000,
                                        random_state=cfg["seed"]),
        )
        model.fit(matrices[0], labels(train))
        scores = model.decision_function(matrices[1])
        metric = macro(labels(valid), scores)
        history.append({"C": c, "macro_f1": metric})
        if metric > best:
            best = metric
            atomic(out / "svm.joblib", lambda p: joblib.dump(model, p))
            write_scores(out, valid, scores)
            json_save(out / "best.json", history[-1])
    json_save(out / "history.json", history)


def fine_fit(out, cfg, encoder, tok, train, valid, resume):
    net = Classifier(encoder, SPECS[cfg["model"]][2], cfg["width"],
                     cfg["dropout"]).to(cfg["device"])
    tx, vx = texts(train), texts(valid)
    scaler = StandardScaler().fit(structure(tx))
    atomic(out / "structure.joblib", lambda p: joblib.dump(scaler, p))
    xt = scaler.transform(structure(tx)).astype(np.float32)
    xv = scaler.transform(structure(vx)).astype(np.float32)
    cached_train = cached_valid = None
    if net.mode == "frozen":
        # The eval-mode frozen encoder is deterministic. Match training autocast and FP32 validation.
        def frozen_vectors(split, titles, amp):
            name = SPECS[cfg["model"]][0]
            key = f"{name}-{cfg['encoder_sha']}-{cfg[split+'_sha']}-{cfg['length']}-v1"
            folder = ROOT/"cache/embeddings"
            folder.mkdir(parents=True,exist_ok=True)
            both = folder/(key+".npz")
            if not amp and both.exists():
                with np.load(both,allow_pickle=False) as data:
                    return data["cls"]
            path = folder/(key+("-bf16" if amp else "-fp32")+"-cls.npy")
            if not path.exists():
                with torch.autocast(device_type=cfg["device"],dtype=torch.bfloat16,enabled=amp):
                    emb=extract(encoder,tok,titles,methods=("cls",),length=cfg["length"],batch=cfg["batch"],device=cfg["device"])[-1,"cls"]
                def save_array(target):
                    with target.open("wb") as stream:
                        np.save(stream,emb,allow_pickle=False)
                atomic(path,save_array)
            return np.load(path,mmap_mode="r",allow_pickle=False)
        cached_train=frozen_vectors("train",tx,cfg.get("precision")=="bfloat16")
        cached_valid=frozen_vectors("validation",vx,False)
    y = torch.from_numpy(labels(train)).to(cfg["device"])
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad],
        lr=cfg["lr"], weight_decay=cfg["weight_decay"],
    )
    steps = cfg["epochs"] * ((len(tx) + cfg["batch"] - 1) // cfg["batch"])
    scheduler = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * steps), steps)
    last = out / "last.pt"
    history, best, start = [], -1.0, 0
    if resume and last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, best, start = saved["history"], saved["best"], saved["epoch"] + 1
        del saved
    for epoch in range(start, cfg["epochs"]):
        if len(history) >= 2 and history[-1]["macro_f1"] < max(row["macro_f1"] for row in history[:-1]):
            break
        seed_all(cfg["seed"] + epoch)
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(len(tx))
        # Random pools preserve stochastic mixing while grouping similar lengths within batches.
        pools = [sorted(order[i:i+cfg["batch"]*32], key=lambda j: len(tx[j]))
                 for i in range(0, len(order), cfg["batch"]*32)]
        blocks = [pool[j:j+cfg["batch"]] for pool in pools for j in range(0,len(pool),cfg["batch"])]
        np.random.default_rng(cfg["seed"] + epoch).shuffle(blocks)
        order = np.concatenate(blocks)
        net.train()
        loss_sum = 0.
        started = time.perf_counter()
        for step, (ids, logits) in enumerate(neural_batches(net, tok, tx, xt, order, cfg, cached_train), 1):
            target = y[torch.as_tensor(ids, device=cfg["device"])]
            loss = nn.functional.cross_entropy(logits, target)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            scheduler.step()
            loss_sum += float(loss.detach().cpu()) * len(ids)
            if step % 200 == 0:
                print(f"epoch={epoch+1} step={step} samples/s={min(step*cfg['batch'],len(tx))/(time.perf_counter()-started):.1f}", flush=True)
        scores = neural_scores(net, tok, vx, xv, cfg, cached_valid)
        metric = macro(labels(valid), scores)
        val_y = labels(valid)
        report = evaluate(val_y, scores >= 0, scores)
        record = {**report, "validation_loss": float(np.mean(np.logaddexp(0, scores) - val_y * scores)),
                  "lr": float(scheduler.get_last_lr()[0]), "epoch": epoch + 1, "loss": loss_sum / len(tx),
                  "macro_f1": metric, "seconds": time.perf_counter() - started}
        history.append(record)
        if metric > best:
            best = metric
            atomic(out / "best.pt", lambda p: torch.save(net.state_dict(), p))
            json_save(out / "best.json", record)
            write_scores(out, valid, scores)
        state = {"model": net.state_dict(), "optimizer": opt.state_dict(),
                 "scheduler": scheduler.state_dict(), "history": history,
                 "best": best, "epoch": epoch}
        atomic(last, lambda p: torch.save(state, p))
        json_save(out / "history.json", history)
        print(json.dumps(record), flush=True)


def synchronize(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def benchmark(tok, encoder, sample, cfg):
    """One untimed warm-up followed by three train forward/backward passes."""
    net = Classifier(encoder, "linear").to(cfg["device"]).train()
    records = []
    for size in sorted(set([1, min(8, cfg["batch"]), cfg["batch"]])):
        n = min(size, len(sample))
        for length in sorted(set([min(32, cfg["length"]), cfg["length"]])):
            tokens, _ = batch_tokens(tok, sample[:n], length, cfg["device"])
            x = torch.zeros((n, len(FEATURES)), device=cfg["device"])
            costs = []
            for iteration in range(4):
                net.zero_grad(set_to_none=True)
                synchronize(cfg["device"])
                started = time.perf_counter()
                logits = net(tokens, x)
                logits.sum().backward()
                synchronize(cfg["device"])
                if iteration:
                    costs.append(time.perf_counter() - started)
            sec = float(np.median(costs))
            records.append({"batch": n, "max_length": length,
                            "padded_tokens": tokens["input_ids"].shape[1],
                            "median_seconds": sec, "titles_per_second": n / sec})
    net.zero_grad(set_to_none=True)
    return records


class Predictor:
    def __init__(self, out, device=None):
        out = Path(out)
        self.cfg = json.loads((out / "config.json").read_text())
        self.cfg["device"] = device or device_name()
        name, self.method, self.mode = SPECS[self.cfg["model"]]
        self.tok, self.encoder = load_encoder(name, self.cfg["device"])
        if self.mode == "svm":
            self.svm = joblib.load(out / "svm.joblib")
        else:
            self.scaler = joblib.load(out / "structure.joblib")
            self.net = Classifier(self.encoder, self.mode, self.cfg["width"],
                                  self.cfg["dropout"]).to(self.cfg["device"])
            self.net.load_state_dict(torch.load(out / "best.pt", map_location="cpu",
                                                weights_only=True))
            self.net.eval()

    def score(self, titles):
        return title_margins(list(titles), self._nonempty_scores)

    def _nonempty_scores(self, titles):
        if self.mode == "svm":
            arrays = extract(self.encoder, self.tok, titles, methods=(self.method,),
                             batch=self.cfg["batch"], length=self.cfg["length"],
                             device=self.cfg["device"])
            return self.svm.decision_function(arrays[-1, self.method])
        x = self.scaler.transform(structure(titles)).astype(np.float32)
        return neural_scores(self.net, self.tok, titles, x, self.cfg)

    def embeddings(self, titles, layers=(-1,), methods=("cls", "mean")):
        return extract(self.encoder, self.tok, list(titles), layers=layers,
                       methods=methods, length=self.cfg["length"],
                       batch=self.cfg["batch"], device=self.cfg["device"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=SPECS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--warmup", type=float, default=.1)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--dropout", type=float, default=.1)
    p.add_argument("--svm-c", type=float, nargs="+", default=[.01, .1, 1.])
    p.add_argument("--device", default=device_name())
    p.add_argument("--resume", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()
    cfg = vars(args).copy()
    cfg.pop("resume")
    cfg.pop("benchmark")
    out = ROOT / "runs" / args.model / str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    folder = ROOT / "data" / "processed"
    rows = []
    for split in ("train", "validation"):
        path = folder / f"{split}.jsonl"
        rows.append([json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s])
        cfg[split + "_sha"] = hash_files([path])
        cfg[split + "_n"] = len(rows[-1])
    base = ROOT / "cache" / "models" / SPECS[args.model][0]
    encoder_files = [p for p in base.glob("*") if p.is_file() and
                     p.suffix in {".bin", ".safetensors", ".json", ".txt", ".model"}]
    cfg.update(encoder_sha=hash_files(encoder_files), structure_features=list(FEATURES),
               torch_version=str(torch.__version__), sklearn_version=sklearn.__version__,
               transformers_version=transformers.__version__, platform=platform.platform())
    seed_all(args.seed)
    tok, encoder = load_encoder(SPECS[args.model][0], args.device)
    if args.benchmark:
        result = benchmark(tok, encoder, texts(rows[0]), cfg)
        json_save(out / "benchmark.json", {"configuration": cfg, "timings": result})
        return
    if SPECS[args.model][2] != "svm" and args.device == "mps":
        precision_file = ROOT/"configs/precision-mps.json"
        if not precision_file.exists():
            from scripts.benchmark_precision import compare
            probe = compare(encoder,tok,rows[0],cfg)
            json_save(precision_file,probe)
        cfg["precision"] = json.loads(precision_file.read_text())["chosen"]
        seed_all(args.seed)
    cfgfile = out / "config.json"
    if cfgfile.exists():
        if json.loads(cfgfile.read_text()) != cfg:
            raise ValueError(f"Configuration or input changed for {out}")
        if not args.resume:
            raise FileExistsError(f"Existing run. Use --resume: {out}")
    json_save(cfgfile, cfg)
    started = time.perf_counter()
    if SPECS[args.model][2] == "svm":
        frozen_fit(out, cfg, encoder, tok, *rows)
    else:
        fine_fit(out, cfg, encoder, tok, *rows, args.resume)
    json_save(out / "completion.json", {"status": "complete",
                                        "invocation_seconds": time.perf_counter() - started})


if __name__ == "__main__":
    main()
