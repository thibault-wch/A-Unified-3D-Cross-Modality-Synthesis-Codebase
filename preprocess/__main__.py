"""ANTs-only preprocessing of a 3D T1 and optional same-subject PET."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess

import nibabel as nib
import numpy as np


def image(path, reference=None):
    img = nib.load(path)
    if len(img.shape) != 3 or not np.isfinite(img.get_fdata(dtype=np.float32)).all():
        raise ValueError(f"Expected finite 3D NIfTI: {path}")
    if reference is not None and (reference.shape != img.shape or not np.allclose(
            reference.affine, img.affine, atol=1e-4, rtol=0)):
        raise ValueError(f"Grid mismatch: {path}")
    return img


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--t1", required=True, type=Path)
    p.add_argument("--pet", type=Path)
    p.add_argument("--out", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--stripped", action="store_true", help="T1 already skull stripped")
    group.add_argument("--mask", type=Path, help="Binary mask on the T1 grid")
    group.add_argument("--extract", nargs=2, type=Path, metavar=("HEAD_TEMPLATE", "BRAIN_PRIOR"))
    p.add_argument("--template", type=Path, help="Skull-stripped reference for template space")
    p.add_argument("--atlas", type=Path, help="Label image on the template grid")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.atlas and not a.template:
        p.error("--atlas requires --template")
    if a.threads < 1:
        p.error("--threads must be positive")
    t1 = image(a.t1)
    if a.pet:
        image(a.pet)
    if a.mask:
        mask = image(a.mask, t1).get_fdata()
        if not np.isin(mask, [0, 1]).all() or not mask.any():
            p.error("--mask must be nonempty and binary")
    if a.extract:
        prior = image(a.extract[1], image(a.extract[0])).get_fdata()
        if prior.min() < 0 or prior.max() > 1 or not prior.any():
            p.error("Extraction probability must be in [0, 1] and nonempty")
    if a.template:
        ref = image(a.template)
        if a.atlas:
            image(a.atlas, ref)

    out = a.out.resolve()
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(a.threads))

    def run(*args):
        cmd = list(map(str, args))
        print(shlex.join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True, env=env)

    def register(fixed, moving, prefix, kind):
        run("antsRegistrationSyNQuick.sh", "-d", 3, "-f", fixed, "-m", moving,
            "-o", out / prefix, "-t", kind, "-n", a.threads)

    def apply(src, fixed, dest, transforms, interpolation="Linear"):
        run("antsApplyTransforms", "-d", 3, "-i", src, "-r", fixed, "-o", dest,
            "-n", interpolation, *[v for transform in transforms for v in ("-t", transform)])

    corrected = out / "t1_n4.nii.gz"
    brain = out / "t1_brain.nii.gz"
    run("N4BiasFieldCorrection", "-d", 3, "-i", a.t1, "-o", corrected)
    if a.extract:
        run("antsBrainExtraction.sh", "-d", 3, "-a", corrected, "-e", a.extract[0],
            "-m", a.extract[1], "-o", out / "extract_")
        mask = out / "extract_BrainExtractionMask.nii.gz"
    elif a.mask:
        mask = a.mask
    else:
        mask = out / "mask.nii.gz"
        run("ThresholdImage", 3, corrected, mask, "0.000001", "1e38", 1, 0)
    run("ImageMath", 3, brain, "m", corrected, mask)
    if not a.dry_run:
        if not image(brain, t1).get_fdata().any():
            raise ValueError("Empty brain after extraction")
    if a.pet:
        register(corrected, a.pet, "pet_to_t1_", "r")
        rigid = out / "pet_to_t1_0GenericAffine.mat"
        apply(a.pet, brain, out / "pet_registered.nii.gz", [rigid])
        run("ImageMath", 3, out / "pet_brain.nii.gz", "m", out / "pet_registered.nii.gz", mask)
        if not a.dry_run:
            if not image(out / "pet_brain.nii.gz", t1).get_fdata().any():
                raise ValueError("Empty PET after registration")
    if a.template:
        register(a.template, brain, "t1_to_ref_", "s")
        affine = out / "t1_to_ref_0GenericAffine.mat"
        forward = [out / "t1_to_ref_1Warp.nii.gz", affine]
        apply(brain, a.template, out / "t1_ref.nii.gz", forward)
        if a.pet:
            apply(a.pet, a.template, out / "pet_ref_unmasked.nii.gz", forward + [rigid])
            apply(mask, a.template, out / "mask_ref.nii.gz", forward, "NearestNeighbor")
            run("ImageMath", 3, out / "pet_ref.nii.gz", "m",
                out / "pet_ref_unmasked.nii.gz", out / "mask_ref.nii.gz")
        if a.atlas:
            apply(a.atlas, brain, out / "atlas_native.nii.gz",
                  [f"[{affine},1]", out / "t1_to_ref_1InverseWarp.nii.gz"], "NearestNeighbor")


if __name__ == "__main__":
    main()
