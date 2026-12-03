"""Compare MPS autocast and FP32 using the same real titles and encoder."""
import time
import torch
import numpy as np
from scholar_title.deep import batch_tokens,Classifier,synchronize,seed_all
from scholar_title.structure import FEATURE_NAMES

def compare(encoder,tok,rows,cfg):
    device=cfg["device"]
    rng=np.random.default_rng(42)
    selected=[rows[i] for i in rng.choice(len(rows),size=32,replace=False)]
    timer=time.perf_counter()
    tokens,_=batch_tokens(tok,[r["title"] for r in selected],cfg["length"],device)
    tokenize_seconds=time.perf_counter()-timer
    targets=torch.tensor([r["label"] for r in selected],device=device)
    x=torch.zeros((len(selected),len(FEATURE_NAMES)),device=device)
    net=Classifier(encoder,"linear").to(device).eval()
    results={}; ref=None
    for dtype in ["float32","bfloat16"]:
        times=[]; max_mem=0
        try:
            for j in range(5):
                net.zero_grad(set_to_none=True)
                synchronize(device);start=time.perf_counter()
                with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=(dtype=="bfloat16")):
                    logits=net(tokens,x)
                loss=torch.nn.functional.cross_entropy(logits.float(),targets)
                loss.backward()
                synchronize(device); elapsed=time.perf_counter()-start
                if j:times.append(elapsed)
                if device=="mps":max_mem=max(max_mem,torch.mps.driver_allocated_memory())
            grad=net.encoder.encoder.layer[-1].output.dense.weight.grad.detach().float().cpu().flatten()
            if ref is None:ref=grad.clone()
            cos=float(torch.nn.functional.cosine_similarity(grad[None,:],ref[None,:]))
            results[dtype]=dict(seconds=float(np.median(times)),loss=float(loss.detach().cpu()),gradient_cosine=cos,
                                allocated_driver_MiB=max_mem/2**20,examples_per_second=len(selected)/np.median(times))
        except RuntimeError as error:
            results[dtype]={"error":str(error)}
    net.zero_grad(set_to_none=True)
    bf=results["bfloat16"]
    chosen="bfloat16" if bf.get("gradient_cosine",0)>.99 and abs(bf["loss"]-results["float32"]["loss"])<.02 and bf["seconds"]<.90*results["float32"]["seconds"] else "float32"
    return dict(chosen=chosen,batch=32,tokenize_seconds=tokenize_seconds,padded_length=tokens["input_ids"].shape[1],measurements=results)
