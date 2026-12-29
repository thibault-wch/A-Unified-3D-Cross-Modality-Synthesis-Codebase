"""Whole-volume metrics with the original zero-padded Gaussian SSIM convention."""
import csv
import math
from statistics import mean, stdev

import torch
import torch.nn.functional as F


def smooth(x, weights):
    radius = len(weights) // 2
    for axis in range(3):
        shape = [1, 1, 1]
        shape[axis] = len(weights)
        pad = [0, 0, 0]
        pad[axis] = radius
        x = F.conv3d(x, weights.view(1, 1, *shape), padding=pad)
    return x


def whole_ssim(x, y, span, window):
    # A halo supplies neighboring voxels without counting them twice.
    radius = window // 2
    offsets = torch.arange(-radius, radius+1, device=x.device, dtype=x.dtype)
    w = torch.exp(-offsets.square() / (2 * 1.5**2))
    w = w / w.sum()
    c1, c2 = (.01 * span)**2, (.03 * span)**2
    total = x.new_zeros(())
    for i in range(0, x.shape[1], 32):
        start = max(0, i-radius)
        end = min(x.shape[1], i+32)
        a, b = x[:, start:end+radius], y[:, start:end+radius]
        inputs = torch.stack((a, b, a*a, b*b, a*b))
        u, v, aa, bb, ab = smooth(inputs, w)[:, :, i-start:end-start]
        luminance = (2*u*v + c1) / (u*u + v*v + c1)
        contrast = (2*(ab-u*v) + c2) / ((aa-u*u) + (bb-v*v) + c2)
        total += (luminance * contrast).sum()
    return (total / x.numel()).item()


@torch.inference_mode()
def scores(x, y, span, window=11):
    if x.shape != y.shape or x.ndim != 4 or x.shape[0] != 1:
        raise ValueError("Expected two [1, X, Y, Z] volumes on one grid")
    if span <= 0 or not math.isfinite(span) or window < 1 or window % 2 == 0:
        raise ValueError("Use a positive range and a positive odd window")
    diff = x-y
    if not torch.isfinite(diff).all():
        raise ValueError("Non-finite intensity")
    mse = diff.square().mean().item()
    return dict(mae=diff.abs().mean().item(),
                psnr=10 * math.log10(span**2 / mse) if mse else math.inf,
                ssim=whole_ssim(x, y, span, window))


def report(rows, output=None, name="metrics"):
    keys = ("mae", "psnr", "ssim")
    means = {k: mean(r[k] for r in rows) for k in keys}
    if output:
        summary = dict(**means, count=len(rows))
        for k in keys:
            values = [r[k] for r in rows]
            summary[k+"_std"] = stdev(values) if len(rows)>1 and all(map(math.isfinite, values)) else ""
        summary_name = "summary" if name == "metrics" else name + "_summary"
        for filename, data in ((name, rows), (summary_name, [summary])):
            if not filename or "/" in filename or "\\" in filename:
                raise ValueError("Expected a plain file stem")
            with (output / (filename+".csv")).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    return means
