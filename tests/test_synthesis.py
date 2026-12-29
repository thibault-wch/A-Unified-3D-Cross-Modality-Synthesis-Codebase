import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from synthesis.__main__ import main
from synthesis.data import manifest, check_images
from synthesis.models import build, FAMILIES, GAN_METHODS
from synthesis.methods import predict, schedule, train_batch


class SynthesisTests(unittest.TestCase):
    def test_combinations(self):
        torch.manual_seed(1)
        x, y = [torch.rand(1, 1, 16, 16, 16) * 2 - 1 for _ in range(2)]
        for family, models in FAMILIES.items():
            for model in models:
                for method in GAN_METHODS if family == "gan" else [None]:
                    for obj in ("ddpm", "flow") if family == "diffusion" else [None]:
                        with self.subTest(model=model, method=method, objective=obj):
                            with torch.device("meta"):
                                full, _ = build(family, model, method=method)
                            self.assertGreaterEqual(sum(p.numel() for p in full.parameters()), 30_000_000)
                            g, d = build(family, model, 16, 8, method)
                            opt = torch.optim.Adam(g.parameters())
                            od = torch.optim.Adam(d.parameters()) if d else None
                            cfg = dict(family=family, method=method, objective=obj, l1=100, cycle=10,
                                       identity=5, pairing="unpaired", patch=16, target_range=[0, 2.6])
                            stats = train_batch(g, d, opt, od, x, y, schedule("cpu") if obj=="ddpm" else None, cfg)
                            self.assertTrue(all(np.isfinite(list(stats.values()))))
                            self.assertTrue(opt.state and (not d or od.state))
                            if method in ("cyclegan", "sharegan"):
                                self.assertNotIn("paired_l1", stats)
                                cfg["pairing"] = "paired"
                                self.assertIn("paired_l1", train_batch(g, d, opt, od, x, y, None, cfg))
                            for sampler in ("euler", "heun") if obj == "flow" else [None]:
                                out = predict(g, x[0], cfg, 2, 7, sampler)
                                self.assertEqual(out.shape, x[0].shape)
                                self.assertTrue(torch.isfinite(out).all())

    def test_latent(self):
        from synthesis.engine import networks
        for model in ("unet", "dit", "mamdit-lite"):
            cfg = dict(family="diffusion", model=model, patch=64, width=8, token=None,
                       method=None, target_range=[0, 2.6], vae="vae.pt")
            net, _ = networks(cfg)
            opt = torch.optim.Adam(p for p in net.parameters() if p.requires_grad)
            x = torch.rand(1, 1, 64, 64, 64)
            for objective in ("ddpm", "flow"):
                cfg["objective"] = objective
                alpha = schedule("cpu") if objective == "ddpm" else None
                train_batch(net, None, opt, None, x, x, alpha, cfg)
                self.assertTrue(all(p.grad is None for p in net.vae.parameters()))
                src = torch.rand(1, 65, 48, 33)
                out = predict(net, src, cfg, 2, 7)
                self.assertEqual(out.shape, src.shape)
                self.assertTrue(torch.isfinite(out).all())

    def test_tracer_conditioning(self):
        from synthesis.data import TRACERS
        torch.manual_seed(42)
        net, _ = build("diffusion", "mamdit-lite", patch=64, width=16, latent=True, classes=3)
        x = torch.randn(1, 64, 8, 8, 8).expand(3, -1, -1, -1, -1)
        labels = torch.arange(len(TRACERS))
        t = torch.ones(3)
        y = net(x, t, labels)
        self.assertEqual(y.shape, (3, 32, 8, 8, 8))
        self.assertTrue(torch.all(torch.pdist(y.flatten(1)) > 0))
        torch.testing.assert_close(net(x, t, labels.flip(0)), y.flip(0))
        y.square().mean().backward()
        self.assertTrue((net.tracer_embed.weight.grad.norm(dim=1) > 0).all())
        with self.assertRaises(ValueError):
            net(x, t)
        with self.assertRaises(ValueError):
            predict(net, x[0], {"tracers": ["fdg"]}, 2, 7, tracer="mk")

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv = root / "pairs.csv"
            rows = ["subject_id,split,source,target"]
            affine = np.diag([-2., 1., 1., 1.])
            rng = np.random.default_rng(3)
            for i, split in enumerate(("train", "val", "test")):
                for kind in ("x", "y"):
                    img = nib.Nifti1Image(rng.random((17, 16, 16), dtype=np.float32), affine)
                    nib.save(img, root / f"{kind}{i}.nii.gz")
                rows.append(f"S{i},{split},x{i}.nii.gz,y{i}.nii.gz")
            csv.write_text("\n".join(rows))
            run = root / "run"
            def cli(*args):
                main([str(a) for a in (*args, "--device", "cpu")])
            cli("train", "--family", "cnn", "--width", 8, "--patch", 16, "--epochs", 1,
                "--manifest", csv, "--out", run)
            cli("resume", "--checkpoint", run/"last.pt", "--manifest", csv, "--epochs", 2)
            self.assertEqual(torch.load(run/"last.pt", weights_only=True)["epoch"], 2)
            cli("evaluate", "--manifest", csv, "--out", root/"eval", "--checkpoint", run/"best.pt")
            self.assertTrue((root/"eval/metrics.csv").exists())
            cli("infer", "--source", root/"x2.nii.gz", "--out", root/"pred.nii.gz", "--checkpoint", run/"best.pt")
            pred = nib.load(root/"pred.nii.gz")
            self.assertEqual(pred.shape, img.shape)
            np.testing.assert_allclose(pred.affine, affine)
            np.testing.assert_allclose(pred.get_fdata(), nib.load(root/"eval/00000.nii.gz").get_fdata())
            nib.save(nib.Nifti1Image(img.get_fdata(), np.eye(4)), root/"y2.nii.gz")
            with self.assertRaises(ValueError):
                check_images(manifest(csv)["test"][0])
            csv.write_text("\n".join(rows).replace("S2", "S0"))
            with self.assertRaises(ValueError):
                manifest(csv)

    def test_native_shapes(self):
        from synthesis.data import Patches, Pair, save_prediction, source_tensor
        class Identity(torch.nn.Module):
            def forward(self, tile, t=None):
                return tile.clone()
        net = Identity()
        cfg = dict(family="cnn", patch=64, target_range=[-1, 1])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for shape in [(192, 224, 192), (128, 128, 128), (35, 65, 77)]:
                x = np.random.default_rng(42).random(shape, dtype=np.float32)
                affine = np.diag([-1., 1.1, 2., 1.])
                affine[:3, 3] = [17, -40, 8]
                src, dst = root/"a.nii", root/"b.nii"
                image = nib.Nifti1Image(x, affine)
                image.set_qform(affine, 1)
                image.set_sform(affine, 2)
                nib.save(image, src)
                tensor = source_tensor(nib.load(src))
                result = predict(net, tensor, cfg, 1, 0)
                torch.testing.assert_close(result, tensor, atol=2e-6, rtol=0)
                save_prediction(image, result, dst)
                restored = nib.load(dst)
                self.assertEqual(restored.shape, shape)
                for which in ("qform", "sform"):
                    np.testing.assert_allclose(getattr(restored, "get_"+which)(), affine, atol=1e-5)
                pair = Pair("example", src, dst)
                a, b = Patches([pair], 64, [-1, 1], augment=True)[0]
                self.assertEqual(tuple(a.shape), (1,64,64,64))
                torch.testing.assert_close(a, b, atol=2e-6, rtol=0)

    def test_unpaired(self):
        from synthesis.data import UnpairedPatches
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv = root/"pairs.csv"
            csv.write_text("subject_id,split,source,target\nA,train,a.nii,\nB,train,,b.nii\n")
            for i, name in enumerate(("a", "b")):
                data = np.random.default_rng(i).random((15+i, 17+i, 19+i), dtype=np.float32)
                nib.save(nib.Nifti1Image(data, np.eye(4)), root/f"{name}.nii")
            with self.assertRaises(ValueError):
                manifest(csv)
            ds = UnpairedPatches(manifest(csv, True)["train"], 16, [0,1])
            a, b = ds[0]
            self.assertEqual(a.shape, b.shape)

    def test_tokens_are_volumetric(self):
        g, _ = build("diffusion", "dit", patch=16, width=16, token=(4, 8, 2))
        x = torch.randn(1, 2, 16, 16, 16)
        self.assertEqual(g.embed(x).shape, (1, 16, 4, 2, 8))
        y = g(x, torch.tensor([37]))
        self.assertEqual(y.shape, (1, 1, 16, 16, 16))
        y.square().mean().backward()
        for coord in (g.position.x, g.position.y, g.position.z):
            self.assertGreater(coord.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            build("diffusion", "dit", 16, 16, token=(3, 4, 4))
        hybrid, _ = build("cnn", "transunet", patch=16, width=8)
        seen = []
        hybrid.bridge.register_forward_pre_hook(lambda module, args: seen.append(args[0].shape))
        hybrid(x[:, :1])
        self.assertEqual(seen, [(1, 64, 2, 2, 2)])

    def test_alignment(self):
        from synthesis.data import training_transform
        transform = training_transform(16, True, True, 1)
        x = torch.rand(1, 23, 19, 17)
        for _ in range(8):
            sample = transform(dict(source=x, target=x.clone()))
            torch.testing.assert_close(sample["source"], sample["target"])

    def test_conditional_skip_dit(self):
        from synthesis.methods import condition
        from synthesis.__main__ import parse
        args = parse(["train", "--family", "diffusion", "--model", "mamdit-lite", "--vae", "vae.pt",
                      "--manifest", "pairs.csv", "--epochs", "1", "--out", "runs/test"])
        net, _ = build(args.family, args.model, patch=16, width=32, token=(4, 8, 8))
        state = torch.randn(2, 1, 16, 16, 16)
        source = torch.randn_like(state, requires_grad=True)
        inputs = condition(state, source)
        with self.assertRaises(ValueError):
            condition(state, source[:1])
        self.assertEqual(net.embed.groups, 2)
        a, b = net.embed(inputs).chunk(2, dim=1)
        c, d = net.embed(condition(state, -source)).chunk(2, dim=1)
        torch.testing.assert_close(a, c)
        self.assertFalse(torch.equal(b, d))
        # Simulate trained AdaLN gates. At initialization all blocks are identities.
        for block in net.blocks:
            torch.nn.init.normal_(block.modulate[-1].weight, std=.02)
        output = net(inputs, torch.tensor([5, 30]))
        self.assertEqual(output.shape, state.shape)
        output.square().mean().backward()
        self.assertGreater(source.grad.abs().sum().item(), 0)
        self.assertEqual(net.skip_logits.numel(), 4)
        self.assertTrue((net.skip_logits.grad.abs() > 0).all())
        for block in net.blocks:
            self.assertGreater(block.attn.in_proj_weight.grad.abs().sum().item(), 0)
