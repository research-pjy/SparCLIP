"""Stream the pinned TEVI generator's outputs without a large in-memory JSON dict."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


def seed_worker(worker):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def main(a):
    # TEVI imports morphoMNIST as a top-level package from its MAD directory.
    root = a.tevi.resolve()
    sys.path[:0] = [str(root), str(root / "MAD")]
    from MAD.prepare import ImageCaptionDatasetCreator

    a.data.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        dest = a.data / split
        if dest.with_suffix(".json").exists() or dest.with_suffix(".mmap").exists():
            raise FileExistsError(f"Choose a new dataset directory for {split}")
        torch.manual_seed(a.seed)
        seed_worker(0)
        dataset = ImageCaptionDatasetCreator(str(a.root), train=split=="train")
        if a.digits:
            dataset = Subset(dataset,range(min(len(dataset),24*a.digits)))
        loader = DataLoader(dataset, batch_size=24, num_workers=a.workers,
                            worker_init_fn=seed_worker)
        count = 0
        fields = ("thickthinnig","swelling","fracture","scaling")
        with dest.with_suffix(".pixels.tmp").open("wb") as pixels, dest.with_suffix(".meta.tmp").open("w") as meta:
            meta.write("{")
            for images, labels, combos in loader:
                images.numpy().astype(np.uint8).tofile(pixels)
                for label, combo in zip(labels.tolist(), combos):
                    row = dict(zip(fields,combo.split("-")), mmap_idx=count, cls_label=label)
                    meta.write(("," if count else "") + json.dumps(str(count)) + ":" + json.dumps(row))
                    count += 1
                if count % 24000 == 0:
                    print(split,count,flush=True)
            meta.write("}")
        dest.with_suffix(".pixels.tmp").rename(dest.with_suffix(".mmap"))
        dest.with_suffix(".meta.tmp").rename(dest.with_suffix(".json"))
        print(split,count,flush=True)
    (a.data/"generation.json").write_text(json.dumps(vars(a),default=str,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tevi", type=Path, default=Path("data/TEVI"))
    p.add_argument("--root", type=Path, default=Path("data/mnist"))
    p.add_argument("--data", type=Path, default=Path("data/morphoMNIST_0"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--digits", type=int, default=0, help="MNIST source examples per split, zero for all")
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
