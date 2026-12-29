import contextlib
import io
import math
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np
import torch

from evaluation.SSIM3D import ssim3D
from evaluation.metrics import scores
from evaluation.evaluation_metrics import evaluate_single_type
from preprocess.__main__ import main


class ProcessingTests(unittest.TestCase):
    def test_whole(self):
        torch.manual_seed(1)
        for shape in [(1, 17, 22, 31), (1, 70, 21, 24)]:
            a, b = torch.rand(shape), torch.rand(shape)
            ref = ssim3D(a[None], b[None], 2.6).item()
            self.assertAlmostEqual(scores(a,b,2.6)["ssim"], ref, places=5)
        a.zero_()
        b.zero_()
        b[0, 0, 0, 0] = 1
        result = scores(a,b,1)
        self.assertAlmostEqual(result["mae"], 1/b.numel())
        self.assertAlmostEqual(result["psnr"], 10*math.log10(b.numel()), places=5)

    def test_pipeline_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            img = path / "image.nii.gz"
            nib.save(nib.Nifti1Image(np.ones((16,17,18)), np.eye(4)), img)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                main(["--t1", str(img), "--pet", str(img), "--mask", str(img),
                      "--template", str(img), "--atlas", str(img), "--dry-run",
                      "--out", str(path / "out")])
            self.assertIn("1InverseWarp", log.getvalue())
            self.assertIn("NearestNeighbor", log.getvalue())
            self.assertIn("-t r", log.getvalue())
            self.assertFalse((path / "out").exists())
            summary = evaluate_single_type(path, path, path, "metrics", device="cpu")
            self.assertEqual(summary["mae"], 0)
            self.assertAlmostEqual(summary["ssim"], 1.)
