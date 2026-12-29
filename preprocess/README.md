# Preprocessing

See [UnifiedNeuroPrep](https://github.com/Precision-Neurointelligence-Lab/UnifiedNeuroPrep) from the Precision Neurointelligence Lab for the latest workflows and a more comprehensive preprocessing pipeline. It supports DICOM and BIDS studies, quality control and output packaging for structural MRI, fMRI, DWI, EEG and FLAIR. See the [project guide](https://precision-neurointelligence-lab.github.io/UnifiedNeuroPrep/) for examples.

## MRI and PET registration with ANTs

For paired T1 and PET scans, use the registration workflow below. It uses [ANTs](https://github.com/ANTsX/ANTs) for all image operations. Install the ANTs binaries **and scripts** on your PATH, plus Python, NumPy and NiBabel. Start with 3D NIfTI volumes. Convert DICOM separately.

### Native T1 space

Run once per subject or session from the repository root. Choose a new output directory each time. Use an existing binary mask on the T1 grid, an already stripped positive-intensity T1 with zero background (`--stripped`), or a full-head template and matching brain probability map (`--extract`).

```bash
python -m preprocess --t1 t1.nii.gz --pet pet.nii.gz --mask brain_mask.nii.gz --out runs/S01
python -m preprocess --t1 t1.nii.gz --extract head.nii.gz prior.nii.gz --out runs/S02
```

The pipeline runs N4 on T1 only, extracts the brain, rigidly registers the same subject's optional PET to the corrected T1, and applies the MRI mask. Use `t1_brain.nii.gz` and `pet_brain.nii.gz` for training. PET intensities are linearly interpolated without SUVR conversion. For a stripped T1, the mask is derived from positive voxels. Inspect the brain boundary and registration before training.

### Optional template space

```bash
python -m preprocess --t1 t1.nii.gz --pet pet.nii.gz --mask brain_mask.nii.gz \
  --template preprocess/MRI_preprocess/MNI152_T1_1mm_brain.nii.gz \
  --atlas labels.nii.gz --threads 4 --out runs/S03
```

SyN maps the T1 brain to the skull-stripped reference. The rigid and nonlinear transforms are composed to sample the original PET once in template space. Outputs are `t1_ref.nii.gz` and `pet_ref.nii.gz`. An optional label atlas on the template grid is mapped back with inverse transforms and nearest-neighbor interpolation to `atlas_native.nii.gz`.

Append `--dry-run` to validate input grids and print commands without running ANTs. Commands fail on a nonzero exit code. Retain the transform files for QC. The older standalone tools in the subdirectories are legacy alternatives and are not invoked by this workflow.
