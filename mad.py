"""Read TEVI MAD grayscale files and deterministically generate partial captions."""
import numpy as np
import torch
from torch.utils.data import Dataset

GROUPS = [list(map(str, range(10))), ["no thickthinning", "thickening", "thinning"],
          ["no swelling", "swelling"], ["no fracture", "fracture"], ["large", "small"],
          ["gray", "red", "green", "blue", "cyan", "magenta", "yellow"]]
NAMES = sum(GROUPS, [])
RGB = np.array([[1,1,1], [1,0,0], [0,1,0], [0,0,1], [0,1,1], [1,0,1], [1,1,0]], np.float32)


def labels(path, n):
    import ijson
    result = np.empty((n, 5), dtype=np.int64)
    count = 0
    with path.open("rb") as stream:
        for key, row in ijson.kvitems(stream, ""):
            if int(key) != count or row["mmap_idx"] != count:
                raise ValueError("Unexpected MAD row ordering")
            result[count] = [row["cls_label"]] + [
                NAMES.index(row[field]) for field in ("thickthinnig", "swelling", "fracture", "scaling")]
            count += 1
    if count != n:
        raise ValueError("Incomplete MAD metadata")
    return result


class MAD(Dataset):
    def __init__(self, root, split, seed, limit=0, synthetic=False):
        rng = np.random.default_rng(seed + int(split == "test"))
        self.path = root / f"{split}.mmap"
        self.images = None
        if synthetic:
            n = limit or 32
            self.images = rng.integers(256, size=(n, 28, 28), dtype=np.uint8)
            attrs = np.column_stack([rng.integers(a,b,n) for a,b in
                                     [(0,10),(10,13),(13,15),(15,17),(17,19)]])
        else:
            if self.path.stat().st_size % 784:
                raise ValueError("Invalid MAD byte count")
            size = self.path.stat().st_size // 784
            attrs = labels(self.path.with_suffix(".json"), size)
            ids = rng.choice(size, limit, replace=False) if limit else np.arange(size)
            attrs = attrs[ids]
            self.ids = ids
            n = len(ids)
        self.attrs = np.column_stack([attrs, rng.integers(19,26,n)])
        chosen = rng.random((n,5)).argsort(1)[:,:3] + 1
        cols = np.column_stack([np.zeros(n, dtype=int), chosen])
        words = np.take_along_axis(self.attrs, rng.permuted(cols, axis=1), axis=1)
        self.tokens = np.column_stack([np.full(n,26), words, np.full(n,27)])

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.memmap(self.path, mode="r", dtype=np.uint8).reshape(-1,28,28)
        pixels = self.images[self.ids[i] if hasattr(self, "ids") else i]
        image = RGB[self.attrs[i,-1]-19,:,None,None] * pixels / 255.
        return torch.from_numpy((image-.1033)/.2913), self.tokens[i], self.attrs[i]
