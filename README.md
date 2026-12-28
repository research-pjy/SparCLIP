# Sparse CLIP on MAD

Does forcing contrastive gradients through sparse visual features produce interpretable concepts?
The three modes use identical seeded captions and colors. Each caption includes the digit and three
other attributes in random order. Full labels are reserved for evaluation.

* base trains a small CLIP from scratch.
* post freezes a base checkpoint and reconstructs normalized 18-D image embeddings.
* joint trains from scratch through a mandatory 256 -> 26 -> 256 TopK SAE before the 18-D projection.
  The loss combines symmetric InfoNCE, detached-target reconstruction MSE and a dead-unit
  residual auxiliary loss. The latter activates after 10,000 idle examples by default.

The default 26 units and K=12 are research choices. TopK allows fewer than K positive values.
The SAE input spaces differ between joint and post, so reconstruction MSE is not directly comparable.
This is a custom PyTorch implementation inspired by TEVI sections 3-4 and Appendix A.
It uses the [authors' generator](https://github.com/neuroexplicit-saar/TEVI/blob/6241b9759e42afc353840003c4ea4ee893ab760f/MAD/prepare.py)
and [model dimensions](https://github.com/neuroexplicit-saar/TEVI/blob/6241b9759e42afc353840003c4ea4ee893ab760f/open_clip/src/open_clip/model_configs/MGAP-ViT-256-18.json).
Initialization, transformer implementation, SAE losses, fixed RGB/caption sampling and metrics
are independent choices. No CG-SAE or caption-conditioned editing stage is used.

## Windows CPU checks

Run in PowerShell from the repository root. PyTorch 2.10 worked locally on Python 3.14.

~~~powershell
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.10.0 torchvision==0.25.0 -r requirements.txt
.venv/Scripts/python -m unittest -v
~~~

Tests use random pixels and fixture metadata. No downloads during tests.

## Colab setup

After pushing your commits, select an A100 and run in a fresh notebook.
Use a repository URL accessible to Colab.

~~~python
from google.colab import drive
drive.mount('/content/drive')
repo = input("Git clone URL ").strip()
!git clone "$repo" project
%cd project
%pip install -q -r requirements.txt
!git clone https://github.com/neuroexplicit-saar/TEVI.git data/TEVI
!git -C data/TEVI checkout 6241b9759e42afc353840003c4ea4ee893ab760f
storage = "/content/drive/MyDrive/clip_sae"
!mkdir -p "$storage"
!python -m unittest -v
~~~

In an existing checkout, use `!git pull --ff-only` from the project directory to update.

### Real-data pilot

Start with 128 MNIST source images per split (3,072 variants each).
Use fresh directories for new runs. The pilot validates execution only.

~~~python
!python prepare.py --digits 128 --data data/pilot
!python train.py --data data/pilot --run runs/pilot --mode joint --set epochs=1
!python evaluate.py --data data/pilot --run runs/pilot --limit 512
~~~

### Full comparison

Generate once. The adapter streams 24 variants per MNIST digit to disk.
Generation needs network access for MNIST and can take substantial CPU time.
It does not resume partial generation. Keep completed files on Drive, then copy
them to runtime storage for faster random reads. Existing official TEVI
train/test .mmap and .json files can also be used directly.

~~~python
!python prepare.py --data "$storage/mad"
~~~

Run the copy again after a runtime reset. Run each training command separately.

~~~python
!mkdir -p data/morphoMNIST_0
!cp "$storage/mad/"*.mmap "$storage/mad/"*.json data/morphoMNIST_0/
!python train.py --mode base --run "$storage/base"
!python train.py --mode post --base "$storage/base/last.pt" --run "$storage/post"
!python train.py --mode joint --run "$storage/joint"
~~~

Training uses CUDA BF16 where supported and CPU FP32 otherwise. Each run stores
config.json, metrics.jsonl and last.pt including optimizer state. Resume at the
last completed epoch using the same dataset. Saved settings override CLI changes.

~~~python
!python train.py --resume --run "$storage/joint"
~~~

Replace joint with base or post as needed. For a sparsity ablation use
`--mode joint --run "$storage/joint-k6" --set k=6 seed=0`. See config.json for all keys.
For matched comparisons keep the seed and sample limits identical.

~~~python
for mode in ["base", "post", "joint"]:
    !python evaluate.py --run "$storage/{mode}" --limit 2048
~~~

Evaluation writes evaluation.json for a seeded test gallery. Semantic Recall@1/5 accepts
any match satisfying every caption token. Retrieval is quadratic in gallery size.
Reports include positive cosine, single-token zero-shot attribute accuracy and, for SAEs,
inactive fraction, active count, MSE and best single-unit ROC-AUC per attribute value.
Selecting the best unit on the evaluation sample is optimistic. These diagnostics alone
cannot establish disentanglement. Validate mappings on separate data and test causal
ablations before drawing conclusions.

## Frozen inference

Use tokenized captions from MAD and normalized images as returned by the dataset.

~~~python
import torch
from model import CLIP
from train import load
from mad import MAD
from pathlib import Path
state = load(Path("runs/pilot/last.pt"))
model = CLIP(state["config"])
model.load_state_dict(state["model"])
model.eval().requires_grad_(False)
x, tokens, attrs = MAD(Path("data/pilot"), "test", state["config"]["seed"])[0]
with torch.inference_mode():
    image_embedding, text_embedding, concepts = model(x[None], torch.tensor(tokens)[None])
~~~

Concepts are sparse activations with learned semantics. The base model returns None
for this output. For SAE models, model.decode(concepts) reconstructs the image embedding.
