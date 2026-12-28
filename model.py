import math
import torch
from torch import nn
import torch.nn.functional as F


def sparse(x, k):
    values, indices = x.relu().topk(k)
    return torch.zeros_like(x).scatter(1, indices, values)


class SAE(nn.Module):
    def __init__(self, dim, c):
        super().__init__()
        n = c["latents"]
        self.c = c
        self.enc = nn.Linear(dim, n)
        self.dec = nn.Linear(n, dim)
        self.register_buffer("idle", torch.zeros(n, dtype=torch.long))

    def forward(self, h):
        scores = self.enc(h - self.dec.bias)
        z = sparse(scores, self.c["k"])
        if self.training:
            self.idle.add_(len(h)).masked_fill_((z > 0).any(0), 0)
        out = self.dec(z)
        residual = h.detach() - out
        dead = self.idle >= self.c["dead_after"]
        extra = sparse(scores.masked_fill(~dead, 0), self.c["aux_k"])
        aux = F.mse_loss(F.linear(extra, self.dec.weight), residual.detach()) * dead.any()
        return out, z, residual.square().mean(), aux


def tower(w, layers, heads):
    return nn.Sequential(*[nn.TransformerEncoderLayer(
        w, heads, 4*w, dropout=0., activation="gelu", batch_first=True, norm_first=True
    ) for _ in range(layers)], nn.LayerNorm(w))


class CLIP(nn.Module):
    def __init__(self, c):
        super().__init__()
        w, d = c["width"], c["dim"]
        self.mode = c["mode"]
        self.patch = nn.Conv2d(3, w, 7, 7, bias=False)
        self.pos = nn.Parameter(torch.randn(1,17,w) * .02)
        self.vision = tower(w, c["layers"], 4)
        self.project = nn.Linear(w,d,bias=False)
        self.words = nn.Embedding(28,w)
        self.tpos = nn.Parameter(torch.randn(1,8,w) * .02)
        self.text = tower(w, c["layers"], 8)
        self.readout = nn.Linear(w,d,bias=False)
        self.scale = nn.Parameter(torch.tensor(math.log(1/.07)))
        if self.mode == "post":
            self.requires_grad_(False)
        if self.mode != "base":
            self.sae = SAE(w if self.mode == "joint" else d, c)

    def encode_text(self, tokens):
        x = self.words(tokens) + self.tpos[:,:tokens.size(1)]
        mask = torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool).triu(1)
        for block in self.text[:-1]:
            x = block(x, src_mask=mask)
        return F.normalize(self.readout(self.text[-1](x[:,-1])).float())

    def decode(self, z):
        x = self.sae.dec(z)
        return F.normalize((self.project(x) if self.mode == "joint" else x).float())

    def visual(self, images):
        patches = self.patch(images).flatten(2).transpose(1,2)
        cls = patches.new_zeros(len(images),1,patches.size(-1))
        h = self.vision(torch.cat([cls,patches],1) + self.pos)[:,0]
        if self.mode != "joint":
            h = F.normalize(self.project(h).float())
        if self.mode == "base":
            return h, None, h.new_zeros(()), h.new_zeros(())
        out, z, rec, aux = self.sae(h)
        if self.mode == "joint":
            out = self.project(out)
        return F.normalize(out.float()), z, rec, aux

    def forward(self, images, tokens):
        image, z, _, _ = self.visual(images)
        return image, self.encode_text(tokens), z

    def loss(self, images, tokens, c):
        image, _, rec, aux = self.visual(images)
        loss = c["recon"] * rec + c["aux"] * aux
        if self.mode != "post":
            t = self.encode_text(tokens)
            logits = (image @ t.T).float() * self.scale.exp().clamp(max=100)
            y = torch.arange(len(image), device=image.device)
            loss = loss + (F.cross_entropy(logits,y) + F.cross_entropy(logits.T,y))/2
        return loss
