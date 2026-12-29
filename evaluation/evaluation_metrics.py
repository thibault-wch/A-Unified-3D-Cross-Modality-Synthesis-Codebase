"""Evaluate two directories of matching, aligned 3D NIfTI volumes."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

if __package__:
    from .metrics import scores, report
else:
    from metrics import scores, report


def evaluate_single_type(real_image_path, generated_image_path, out_results_dir, methodname,
                         data_range=2.6, window_size=11, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for path in sorted(Path(real_image_path).iterdir()):
        if not path.name.endswith((".nii", ".nii.gz")):
            continue
        truth = nib.load(path)
        pred = nib.load(Path(generated_image_path) / path.name)
        if truth.shape != pred.shape or len(truth.shape) != 3 or not np.allclose(
                truth.affine, pred.affine, atol=1e-4, rtol=0):
            raise ValueError(f"Expected matching 3D grids for {path.name}")
        x, y = [torch.as_tensor(img.get_fdata(dtype=np.float32), device=device)[None]
                for img in (truth, pred)]
        rows.append(dict(name=path.name, **scores(x, y, data_range, window_size)))
    if not rows:
        raise ValueError("No NIfTI pairs found")
    output = Path(out_results_dir)
    output.mkdir(parents=True, exist_ok=True)
    return report(rows, output, methodname)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("real_image_path", "generated_image_path"):
        p.add_argument("--"+key, "-"+key, required=True)
    for key, value in (("methodname", "metrics"), ("out_results_dir", "logs"),
                       ("data_range", 2.6), ("window_size", 11)):
        p.add_argument("--"+key, "-"+key, type=type(value), default=value)
    p.add_argument("--device")
    print(evaluate_single_type(**vars(p.parse_args())))
