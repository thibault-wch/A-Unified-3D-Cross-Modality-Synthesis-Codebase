# Whole-volume 3D evaluation

Run from the repository root. Match generated and reference NIfTI files by filename, shape and affine.

```bash
python -m evaluation.evaluation_metrics --real_image_path real --generated_image_path generated \
  --out_results_dir runs/metrics --data_range 2.6 --window_size 11
```

The training CLI also accepts `python -m synthesis evaluate --checkpoint runs/unet/best.pt --manifest pairs.csv --out runs/test`. Its intensity range comes from the checkpoint. Standalone evaluation assumes the lower bound is zero. For nonzero lower bounds, subtract the same lower bound from both inputs before standalone evaluation.

- MAE averages absolute errors over all voxels, including background.
- PSNR uses the specified intensity span and whole-volume MSE. Exact matches yield positive infinity.
- 3D SSIM uses a Gaussian window (default 11³, sigma 1.5) and zero padding. Separable filtering and overlapping slabs reduce intermediate storage. Each voxel contributes once to the final mean.

`metrics.csv` contains one row per scan. `summary.csv` gives scan-level means, sample standard deviations and count. Standard deviation is blank for one scan or nonfinite values. Multiple visits of the same subject are separate scans.
