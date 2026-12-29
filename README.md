![Unified 3D Cross-Modality Synthesis. Preprocess scans, choose CNN, GAN or latent diffusion, then sample and evaluate whole volumes.](docs/overview.png)

Train and evaluate 3D image translation models on paired or unpaired NIfTI scans. The same checkpoint handles different volume shapes through MONAI sliding-window inference.

[Preprocessing](preprocess/README.md) · [Training and sampling](docs/training.md) · [Whole-volume evaluation](evaluation/README.md)

| Family | Method | Backbone |
| --- | --- | --- |
| CNN | L1 regression | UNet, ResUNet, TransUNet |
| GAN | Pix2Pix, CycleGAN, ShareGAN | UNet, ResUNet, TransUNet |
| Diffusion | DDPM, flow matching | Diffusion UNet, DiT, `mamdit-lite` |

## Quick start

Use Python 3.10+ and run from the repository root.

```bash
python -m pip install -r requirements-training.txt
python -m synthesis models
```

Create `pairs.csv` with registered image pairs. Keep each subject in one split.

```csv
subject_id,split,source,target
S01,train,mri/01.nii.gz,pet/01.nii.gz
S02,val,mri/02.nii.gz,pet/02.nii.gz
S03,test,mri/03.nii.gz,pet/03.nii.gz
```

Train a baseline and generate a volume. Set the target intensity range for your data.

```bash
python -m synthesis train --manifest pairs.csv --family cnn --model unet \
  --target-range 0 2.6 --augment --epochs 100 --out runs/unet
python -m synthesis infer --checkpoint runs/unet/best.pt \
  --source mri/03.nii.gz --out prediction.nii.gz
```

## Citation

If you use this codebase in your research, please cite our [MaM-DiT paper](https://doi.org/10.59717/j.xinn-inform.2026.100048) in *The Innovation Informatics*. If you find it useful, please consider starring the repository.

```bibtex
@article{wang2026manifold,
  title = {Manifold diffusion transformer enables diagnostic multi-tracer {PET} synthesis from {MRI} for early detection of {Alzheimer's} disease},
  author = {Wang, Chenhui and Piao, Sirong and Wang, Jie and Li, Zhaoyang and Chen, Tao and Cui, Mei and Zhao, Jun and Guo, Qihao and Zhang, Junping and Xie, Fang and Li, Yuxin and Shan, Hongming},
  journal = {The Innovation Informatics},
  volume = {2},
  number = {2},
  pages = {100048},
  year = {2026},
  doi = {10.59717/j.xinn-inform.2026.100048}
}
```
