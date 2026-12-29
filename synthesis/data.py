"""Manifest parsing, spatial checks and paired patch sampling."""
import csv
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai import transforms as T
from torch.utils.data import Dataset


TRACERS = ("av45", "fdg", "mk")


@dataclass(frozen=True)
class Pair:
    subject: str
    source: Path | None
    target: Path | None
    tracer: str | None = None


def manifest(path, unpaired=False):
    path = Path(path)
    splits = {"train": [], "val": [], "test": []}
    seen = {}
    records = set()
    target_labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"subject_id", "split", "source", "target"}.issubset(rows.fieldnames or []):
            raise ValueError("Manifest must have subject_id,split,source,target columns")
        for n, row in enumerate(rows, 2):
            fields = [str(row.get(k) or "").strip() for k in ("subject_id", "split", "source", "target")]
            subject, split, src, dst = fields
            single = split == "train" and unpaired
            if not subject or split not in splits or not (src or dst) or (not single and not (src and dst)):
                raise ValueError(f"Invalid subject_id, split, source or target at row {n}")
            tracer = (row.get("tracer") or "").strip().lower() or None
            if tracer and tracer not in TRACERS:
                raise ValueError(f"Unknown tracer at row {n}. Choose from {TRACERS}")
            pair = Pair(subject, (path.parent / src).resolve() if src else None,
                        (path.parent / dst).resolve() if dst else None, tracer)
            if pair.source == pair.target:
                raise ValueError(f"Identical source and target at row {n}")
            for key in (subject, pair.source, pair.target):
                if key is None:
                    continue
                if seen.setdefault(key, split) != split:
                    raise ValueError(f"Subject or file crosses splits at row {n}")
            if pair.target and target_labels.setdefault(pair.target, tracer) != tracer:
                raise ValueError(f"Conflicting tracer labels for a target at row {n}")
            key = (pair.source, pair.target)
            if key in records:
                raise ValueError(f"Duplicate pair at row {n}")
            records.add(key)
            splits[split].append(pair)
    return splits


def check_images(pair):
    x, y = nib.load(pair.source), nib.load(pair.target)
    if len(x.shape) != 3 or x.shape != y.shape or not np.allclose(x.affine, y.affine, atol=1e-4, rtol=0):
        raise ValueError(f"Expected co-registered 3D inputs for {pair.subject}")
    return x, y


def volume(image):
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError(f"Invalid 3D volume: {image.get_filename()}")
    return torch.from_numpy(np.ascontiguousarray(data)).unsqueeze(0)


def source_tensor(image):
    x = volume(image)
    lo, hi = np.percentile(x.numpy(), [0, 99.5])
    if hi <= lo:
        raise ValueError(f"Insufficient source intensity variation: {image.get_filename()}")
    return ((x - float(lo)) / float(hi - lo)).clamp_(0, 1).mul_(2).sub_(1)


def save_prediction(source, prediction, path):
    header = source.header.copy()
    header.set_data_dtype(np.float32)
    output = nib.Nifti1Image(prediction.squeeze(0).cpu().numpy(), source.affine, header)
    for form in ("qform", "sform"):
        matrix, code = getattr(source, "get_" + form)(coded=True)
        getattr(output, "set_" + form)(matrix, int(code))
    nib.save(output, path)


def training_transform(patch, paired, augment, seed):
    keys = ("source", "target") if paired else ("image",)
    ops = [
        T.SpatialPadd(keys, spatial_size=(patch,)*3, mode="replicate"),
        T.RandSpatialCropd(keys, roi_size=(patch,)*3, random_size=False),
    ]
    if augment:
        ops.extend([
            T.RandFlipd(keys, prob=.5, spatial_axis=0),
            T.RandAffined(keys, prob=.35, rotate_range=(.08,)*3, translate_range=(3,)*3,
                          scale_range=(.05,)*3, mode="bilinear", padding_mode="border"),
        ])
    return T.Compose(ops).set_random_state(seed=seed)


class Patches(Dataset):
    def __init__(self, pairs, patch, target_range, augment=False, seed=42):
        self.pairs, self.bounds = pairs, target_range
        self.transform = training_transform(patch, True, augment, seed)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        src, dst = check_images(self.pairs[index])
        lo, hi = self.bounds
        data = self.transform(dict(source=source_tensor(src), target=volume(dst).clamp(lo, hi)))
        return data["source"].as_tensor().clone(), (data["target"].as_tensor()-lo)*(2/(hi-lo))-1


class TracerPatches(Patches):
    def __getitem__(self, index):
        return (*super().__getitem__(index), TRACERS.index(self.pairs[index].tracer))


class UnpairedPatches(Dataset):
    def __init__(self, pairs, patch, target_range, augment=False, seed=42):
        self.sources = [r.source for r in pairs if r.source]
        self.targets = [r.target for r in pairs if r.target]
        if not self.sources or not self.targets:
            raise ValueError("Unpaired training requires both domains")
        self.bounds = target_range
        self.transform = training_transform(patch, False, augment, seed)

    def __len__(self):
        return max(len(self.sources), len(self.targets))

    def __getitem__(self, index):
        a = self.sources[index % len(self.sources)]
        b = self.targets[torch.randint(len(self.targets), ()).item()]
        lo, hi = self.bounds
        x = self.transform({"image": source_tensor(nib.load(a))})["image"].as_tensor()
        y = self.transform({"image": volume(nib.load(b)).clamp(lo, hi)})["image"].as_tensor()
        return x.clone(), (y-lo)*(2/(hi-lo))-1
