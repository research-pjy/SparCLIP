import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader

from mad import GROUPS, MAD, NAMES
from model import CLIP
from train import load


def retrieval(image, text, attrs, words):
    result = {}
    for name, q, gallery in [("i2t",image,text), ("t2i",text,image)]:
        hits = []
        for i in range(0,len(q),256):
            idx = (q[i:i+256] @ gallery.T).topk(min(5,len(q))).indices
            if name == "i2t":
                a, w = attrs[i:i+256,None], words[idx]
            else:
                a, w = attrs[idx], words[i:i+256,None]
            hits.append((w.unsqueeze(-1)==a.unsqueeze(-2)).any(-1).all(-1))
        match = torch.cat(hits)
        for k in (1,5):
            if k <= len(q):
                result[f"{name}_semantic_R{k}"] = match[:,:k].any(1).float().mean().item()
    return result


def concept_scores(z, attrs):
    ranks = rankdata(z.cpu().numpy(), axis=0)
    scores = {}
    for j,name in enumerate(NAMES):
        positive = (attrs==j).any(1).cpu().numpy()
        n = int(positive.sum())
        if 0 < n < len(z):
            auc = (ranks[positive].sum(0)-n*(n+1)/2)/(n*(len(z)-n))
            scores[name] = dict(latent=int(auc.argmax()), auc=float(auc.max()))
    return scores


@torch.no_grad()
def evaluate(run, data, limit):
    state = load(run/"last.pt")
    c = state["config"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIP(c).to(device).eval()
    model.load_state_dict(state["model"])
    ds = MAD(data,"test",c["seed"],limit,c["synthetic"])
    images, texts, codes = [], [], []
    mse = 0.
    for x,t,_ in DataLoader(ds,batch_size=c["batch"]):
        image,z,rec,_ = model.visual(x.to(device))
        images.append(image)
        texts.append(model.encode_text(t.to(device)))
        if z is not None:
            codes.append(z)
            mse += rec.item()*len(x)
    image, text = torch.cat(images), torch.cat(texts)
    attrs = torch.as_tensor(ds.attrs,device=device)
    words = torch.as_tensor(ds.tokens[:,1:-1],device=device)
    result = retrieval(image,text,attrs,words)
    result.update(samples=len(ds), epoch=state["epoch"], synthetic=c["synthetic"],
                  cosine=(image*text).sum(1).mean().item())
    prompts = torch.tensor([[26,i,27] for i in range(26)],device=device)
    logits = image @ model.encode_text(prompts).T
    for i,(name,group) in enumerate(zip(["digit","thickness","swelling","fracture","scale","color"],GROUPS)):
        start = NAMES.index(group[0])
        pred = start + logits[:,start:start+len(group)].argmax(1)
        result[name] = (pred==attrs[:,i]).float().mean().item()
    if codes:
        z = torch.cat(codes)
        result.update(reconstruction_mse=mse/len(ds), inactive_fraction=(z==0).all(0).float().mean().item(),
                      mean_active=(z>0).float().sum(1).mean().item(), best_auc=concept_scores(z,attrs))
    report = json.dumps(result,indent=2)
    (run/"evaluation.json").write_text(report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("data/morphoMNIST_0"))
    p.add_argument("--limit",type=int,default=2048)
    a = p.parse_args()
    evaluate(a.run,a.data,a.limit)
