import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mad import MAD
from model import CLIP


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def train(a):
    state = load(a.run / "last.pt") if a.resume else None
    if state:
        c = state["config"]
        start = state["epoch"]
    else:
        a.run.mkdir(parents=True, exist_ok=False)
        c = json.loads(a.config.read_text())
        for entry in a.set:
            key, value = entry.split("=",1)
            if key not in c:
                raise ValueError(key)
            c[key] = json.loads(value)
        c.update(mode=a.mode, synthetic=a.synthetic, base=str(a.base))
        start = 0
    torch.manual_seed(c["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIP(c)
    if state:
        model.load_state_dict(state["model"])
    elif c["mode"] == "post":
        base = load(a.base)
        if base["config"]["mode"] != "base" or any(
            base["config"][k] != c[k] for k in ("seed","limit","synthetic","width","layers","dim")
        ):
            raise ValueError("Use a matching baseline checkpoint")
        model.load_state_dict(base["model"], strict=False)
    model.to(device)
    data = MAD(a.data, "train", c["seed"], c["limit"], c["synthetic"])
    loader = DataLoader(data, batch_size=c["batch"], shuffle=True, drop_last=True,
                        num_workers=c["workers"], persistent_workers=c["workers"]>0,
                        pin_memory=device.type=="cuda", generator=torch.Generator())
    if not len(loader) or c["batch"] < 2:
        raise ValueError("Need at least one full batch of two or more samples")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], weight_decay=c["decay"])
    if state:
        opt.load_state_dict(state["optimizer"])
    (a.run / "config.json").write_text(json.dumps(c,indent=2))
    peak = c["post_lr" if c["mode"]=="post" else "lr"]
    warm = min(c["warmup"],c["epochs"]-1)*len(loader)
    steps = c["epochs"]*len(loader)
    bf16 = device.type=="cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(start,c["epochs"]):
        loader.sampler.generator = torch.Generator().manual_seed(c["seed"]+epoch)
        total = torch.zeros((),device=device)
        for i,(x,t,_) in enumerate(loader):
            step = epoch*len(loader)+i
            factor = (step+1)/max(1,warm) if step<warm else (
                1+math.cos(math.pi*(step-warm)/(steps-warm)))/2
            opt.param_groups[0]["lr"] = peak*factor
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=bf16):
                loss = model.loss(x.to(device),t.to(device),c)
            loss.backward()
            opt.step()
            total += loss.detach()
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite epoch loss")
        record = dict(epoch=epoch+1, loss=total.item()/len(loader), lr=peak*factor)
        print(record,flush=True)
        tmp = a.run / "next.pt"
        torch.save(dict(config=c,epoch=epoch+1,model=model.state_dict(),
                        optimizer=opt.state_dict()),tmp)
        tmp.replace(a.run / "last.pt")
        with (a.run / "metrics.jsonl").open("a") as log:
            print(json.dumps(record),file=log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/morphoMNIST_0"))
    p.add_argument("--config", type=Path, default=Path("config.json"))
    p.add_argument("--mode", choices=["joint","base","post"],default="joint")
    p.add_argument("--base", type=Path)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not args.resume and args.mode=="post" and not args.base:
        p.error("--mode post needs --base")
    train(args)
