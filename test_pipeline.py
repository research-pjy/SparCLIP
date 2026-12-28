import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from evaluate import evaluate
from mad import MAD
from model import CLIP
from train import train, load


class Pipeline(unittest.TestCase):
    def test_generator_adapter(self):
        from prepare import main
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            mad = path / "MAD"
            package = mad / "morphoMNIST" / "morphomnist"
            package.mkdir(parents=True)
            (package / "morpho.py").touch()
            (mad / "prepare.py").write_text(
                "from morphoMNIST.morphomnist import morpho\n"
                "import torch\n"
                "def ImageCaptionDatasetCreator(root, train):\n"
                "    return [(torch.ones(28,28),3,'thinning-swelling-fracture-small')]*48\n"
            )
            with patch.object(sys, "path", sys.path.copy()), patch.dict(sys.modules):
                main(SimpleNamespace(tevi=path, root=path, data=path, seed=0, workers=0, digits=1))
            for split in ("train","test"):
                ds = MAD(path,split,0)
                self.assertEqual(len(ds),24)
                self.assertEqual(ds[0][2][:5].tolist(),[3,12,14,16,18])
                del ds  # release the Windows memory map before temporary directory cleanup

    def test_mad(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"train.mmap").write_bytes(bytes([255])*784)
            row = dict(mmap_idx=0, cls_label=7, thickthinnig="thinning",
                       swelling="swelling", fracture="no fracture", scaling="small")
            (root/"train.json").write_text(json.dumps({"0":row}))
            x,t,a = MAD(root,"train",0)[0]
            self.assertEqual(x.shape,(3,28,28))
            self.assertEqual(a[:5].tolist(),[7,12,14,15,18])
            self.assertIn(7,t[1:-1])
            self.assertEqual(len(set(t[1:-1]) & set(a)),4)

    def test_experiments(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ("base","post","joint"):
                args = SimpleNamespace(run=root/mode, data=root, resume=False, synthetic=True,
                    config=Path("config.json"), mode=mode, base=root/"base"/"last.pt",
                    set=["width=16","layers=1","batch=8","epochs=2","workers=0","limit=16"])
                train(args)
                state = load(args.run/"last.pt")
                with patch("builtins.print"):
                    evaluate(args.run,root,16)
                if mode=="post":
                    for key,value in load(args.base)["model"].items():
                        self.assertTrue(torch.equal(value,state["model"][key]))
            c = state["config"]
            m = CLIP(c)
            x = torch.randn(8,3,28,28)
            t = torch.randint(0,26,(8,6))
            im,txt,z = m(x,t)
            self.assertTrue(torch.allclose(m.decode(z),im))
            self.assertLessEqual((z>0).sum(1).max(),c["k"])
            (im*txt).sum().backward()
            for layer in (m.patch,m.sae.enc,m.sae.dec,m.project):
                self.assertGreater(layer.weight.grad.abs().sum(),0)
            args.run = root/"interrupted"
            save = torch.save
            def interrupt(obj,path):
                if obj["epoch"]==2:
                    raise InterruptedError
                save(obj,path)
            with patch("torch.save",interrupt), self.assertRaises(InterruptedError):
                train(args)
            args.resume = True
            train(args)
            resumed = load(args.run/"last.pt")
            for key,value in state["model"].items():
                self.assertTrue(torch.equal(value,resumed["model"][key]),key)


if __name__ == "__main__":
    unittest.main()
