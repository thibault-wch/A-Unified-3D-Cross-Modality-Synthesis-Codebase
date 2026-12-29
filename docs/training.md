# Training and sampling guide

## Install

Use Python 3.10+ in a fresh environment. Install a PyTorch build appropriate for your accelerator, then run from the repository root.

```bash
python -m pip install -r requirements-training.txt
python -m synthesis models
python -m unittest discover -s tests -v
```

The tests generate temporary NIfTI volumes and use reduced widths for CPU training. Training automatically selects CUDA when available. Use `--device cpu` for a small smoke test.

## Prepare volumes

See [Preprocessing](../preprocess/README.md) for MRI and PET registration, skull stripping and atlas processing.

Supply single-channel 3D NIfTI images. Register paired scans to the same voxel grid and check alignment visually. Shape and affine are checked before paired cropping. Matching headers alone cannot establish anatomical alignment.

Create a local CSV with paths relative to the CSV directory or absolute paths. Keep every visit of a subject in the same split. The loader rejects subject IDs or resolved paths shared across splits.

```csv
subject_id,split,source,target
example01,train,mri/01.nii.gz,pet/01.nii.gz
example02,val,mri/02.nii.gz,pet/02.nii.gz
example03,test,mri/03.nii.gz,pet/03.nii.gz
```

### Paired and unpaired training

CycleGAN and ShareGAN default to `--pairing unpaired`. For registered pairs, set `--pairing paired` to add direct L1 supervision in both directions. Pix2Pix, CNN and diffusion models require paired training data.

For unpaired training, replace the training rows with independent source and target lists. The domains can have different sizes and shapes. The loader samples targets independently. **Validation and quantitative testing require aligned pairs**, even if training is unpaired. Standalone inference requires only the source image.

```csv
subject_id,split,source,target
example04,train,mri/04.nii.gz,
example05,train,,pet/05.nii.gz
example06,train,,pet/06.nii.gz
example07,val,mri/07.nii.gz,pet/07.nii.gz
```

Each source volume is clipped at its 0th and 99.5th percentiles and scaled to [-1, 1]. Set `--target-range MIN MAX` for the target modality. The default [0, 2.6] follows the PET example. Training clips targets to this range. Predictions return to the original target units. Evaluation compares them with the original, unclipped targets.

**Volume shape is automatic.** The same checkpoint accepts 192 × 224 × 192, 128 × 128 × 128 and irregular shapes. No fixed whole-volume resize is applied. The default `--patch 64` sets the training crop and inference window side, not the scan dimensions. Use a multiple of eight, at least 16. MONAI pads short axes, samples one random crop per dataset item per epoch, and blends inference windows with 50% overlap and Gaussian weights. Predictions preserve the source grid, affine and spatial form codes.

Enable `--augment` for random axis-0 flipping and modest 3D rotations, translations and scaling. Paired inputs receive the same random transform. Unpaired domains draw transforms independently. Validation, testing and inference use no random augmentation.

## Train

Use a new output folder per experiment. For a quick CNN or GAN CPU check, add `--width 8 --patch 16 --device cpu` and set epochs to 1.

```bash
python -m synthesis train --manifest pairs.csv --family cnn --model transunet --augment --epochs 100 --out runs/transunet

python -m synthesis train --manifest pairs.csv --family gan --method pix2pix --model resunet --epochs 100 --out runs/pix2pix

python -m synthesis train --manifest unpaired.csv --family gan --method cyclegan --model unet --pairing unpaired --augment --epochs 100 --out runs/cycle

python -m synthesis train --manifest pairs.csv --family gan --method sharegan --model transunet --pairing paired --epochs 100 --out runs/share

python -m synthesis train-vae --manifest pairs.csv --epochs 100 --out runs/vae

python -m synthesis train --manifest pairs.csv --family diffusion --vae runs/vae/vae.pt --objective ddpm --model unet --steps 20 --epochs 100 --out runs/ddpm

python -m synthesis train --manifest pairs.csv --family diffusion --vae runs/vae/vae.pt --objective flow --model dit --token 2 2 2 --epochs 100 --out runs/flow
```

- **Pix2Pix** uses a conditional 3D PatchGAN and an L1 term. **CycleGAN** trains two independent generators. **ShareGAN** uses one shared generator with direction-controlled adaptive instance normalization. Alpha 0 maps source to target and alpha 1 maps back.
- Both bidirectional methods use two discriminators, least-squares adversarial loss, cycle loss and identity loss. Defaults are `--cycle 10 --identity 5 --l1 100`. Use `--identity 0` to disable identity passes.
- **TransUNet** attends over a 3D feature grid after three encoder reductions. **DiT** embeds non-overlapping latent blocks with a 3D convolution, uses separate learned positions for each spatial axis and reconstructs with a 3D transposed convolution. Each dimension of `--token X Y Z` must divide the latent window side. The default 2 × 2 × 2 tokens in an 8³ latent window produce a 4 × 4 × 4 grid. Smaller tokens increase attention memory.
- **DDPM** predicts noise over 1,000 linear-schedule steps. **Flow matching** predicts velocity along straight paths from noise to target. Both concatenate the source with the evolving target. At sampling time a single noise field spans the entire scan and patch estimates are blended before each global update.

### Conditioning

Each pair contains a single-channel source and a single-channel target. Without a tracer column, train a separate checkpoint per target. For multiple PET targets, use the labelled example below.

Train the shared 3D VAE with L1 reconstruction and KL divergence (weight `1e-6`). Optionally enable a least-squares 3D PatchGAN after a warmup and a frozen SqueezeNet LPIPS loss on 20% of slices per axis. Both weights default to zero. Neither stage uses a modality classification loss. Only the VAE uses these optional losses. The denoiser predicts noise or velocity with MSE.

```bash
# Install only for perceptual loss. Match torchvision to the installed PyTorch build.
python -m pip install lpips==0.1.4
python -m synthesis train-vae --manifest pairs.csv --epochs 100 --out runs/vae_adv \
  --adv-weight 0.1 --adv-warmup 10 --perceptual-weight 0.1
```

The first perceptual run needs cached or downloadable SqueezeNet weights. Use a crop of at least 32 voxels per axis. The weights above are example settings.

Check reconstruction quality on held-out validation scans before training a denoiser. Use the same target range for both stages. The VAE is frozen and included in each diffusion checkpoint.

Use a voxel window divisible by 64 for diffusion. The VAE reduces each axis by eight and maps a 64³ crop to 32 × 8 × 8 × 8. During training, the target is sampled from its posterior. The source uses its posterior mean throughout training and sampling. Concatenate the evolving target first and the fixed source second, yielding 64 channels. Sampling encodes once, operates on a single latent volume, then decodes and crops to the original grid for evaluation.

| Model | Image conditioning | Time conditioning | Long skips |
| --- | --- | --- | --- |
| `unet` | Concatenate before the first 3D convolution | Per-block additive biases | Concatenate encoder and decoder features |
| `dit` | Joint 64-channel 3D patch projection | Adaptive LayerNorm and residual gates | None |
| `mamdit-lite` | Independent 3D patch projections, then feature concatenation | Adaptive LayerNorm and residual gates | Four learned blends across a central block |

The Lite model uses a grouped 3D convolution. With the default width, each input contributes 256 features to a 512-dimensional token. Blocks 1–4 feed blocks 9–6 in reverse order. Each decoder block receives `(1-g) * skip + g * current`, with its own sigmoid gate initialized to 0.5. The Lite model omits classifier-free guidance.

```bash
python -m synthesis train --manifest pairs.csv --family diffusion --vae runs/vae/vae.pt --model mamdit-lite --objective ddpm --epochs 100 --out runs/lite
python -m synthesis infer --source mri.nii.gz --checkpoint runs/lite/best.pt --sampler ddim --steps 50 --out lite.nii.gz
```

For flow matching, train with `--objective flow` in a separate directory and use `--sampler euler` or `--sampler heun`.

### Three PET targets

For `mamdit-lite`, add a `tracer` column to every row. Use one row per available MRI–PET pair. The same MRI can appear in multiple rows within a split. All targets must use the same intensity range. Include each evaluation tracer in training.

```csv
subject_id,split,source,target,tracer
S01,train,mri/01.nii.gz,av45/01.nii.gz,av45
S01,train,mri/01.nii.gz,fdg/01.nii.gz,fdg
S02,train,mri/02.nii.gz,mk/02.nii.gz,mk
S03,val,mri/03.nii.gz,fdg/03.nii.gz,fdg
S04,test,mri/04.nii.gz,mk/04.nii.gz,mk
```

Save this format as `tracers.csv`. For real studies, include representative cases of each tracer in validation and testing.

```bash
python -m synthesis train-vae --manifest tracers.csv --epochs 100 --out runs/shared
python -m synthesis train --manifest tracers.csv --family diffusion --model mamdit-lite \
  --vae runs/shared/vae.pt --objective flow --epochs 100 --out runs/multi
python -m synthesis infer --checkpoint runs/multi/best.pt --source mri/04.nii.gz \
  --tracer mk --steps 20 --out mk_prediction.nii.gz
```

The class embedding (AV45 = 0, FDG = 1, MK = 2) sets per-channel AdaIN scale and shift across spatial tokens. It also adds to the time embedding before each block's adaptive LayerNorm. The tracer stays fixed during DDIM, Euler or Heun sampling. Inference requires a tracer present in the training data. Evaluation reads labels from the CSV and writes overall and per-tracer summaries. Existing unlabelled checkpoints cannot switch targets.

### Default model sizes

Trainable parameters in millions for 64³ windows. The last column gives FP32 generator weights only. Training also needs memory for activations, gradients, discriminators and optimizer state.

| Generator or denoiser | CNN / Pix2Pix | CycleGAN (both) | ShareGAN | Single network MiB |
| --- | ---: | ---: | ---: | ---: |
| UNet | 34.99 | 69.98 | 35.00 | 133.48 |
| ResUNet | 35.53 | 71.06 | 35.54 | 135.54 |
| TransUNet | 44.86 | 89.71 | 44.86 | 171.11 |
| Diffusion UNet | 36.27M denoiser | — | — | 138.34 |
| DiT | 38.74M denoiser | — | — | 147.77 |
| `mamdit-lite` | 43.33M denoiser | — | — | 165.30 |

The optional three-class embedding and AdaIN projection add 0.53M parameters at width 512. The frozen VAE adds 4.03M parameters. Pix2Pix adds 4.12M discriminator parameters. CycleGAN and ShareGAN add 8.22M. Run `python -m synthesis models` for exact counts. Default width is 80 for convolutional backbones and 512 for DiT.

## Inference and evaluation

Each run stores configuration, epoch history, the best generator by validation MAE and a resumable last checkpoint. Resume with the original manifest and a larger total epoch count.

```bash
python -m synthesis resume --manifest pairs.csv --checkpoint runs/flow/last.pt --epochs 150
python -m synthesis infer --checkpoint runs/flow/best.pt --source mri.nii.gz --sampler heun --steps 20 --seed 42 --out prediction.nii.gz
python -m synthesis infer --checkpoint runs/ddpm/best.pt --source mri.nii.gz --sampler ddim --steps 50 --out ddpm.nii.gz
python -m synthesis infer --checkpoint runs/share/best.pt --source mri.nii.gz --out share.nii.gz
python -m synthesis evaluate --checkpoint runs/flow/best.pt --manifest pairs.csv --split test --out runs/flow/test
```

Flow accepts `euler` or `heun` (default). DDPM uses deterministic DDIM given the initial noise. Inference exports source-to-target predictions. Evaluation saves numbered NIfTI files, a per-case `metrics.csv` and a `summary.csv` with means, sample standard deviations and scan count. MAE, PSNR and 3D SSIM use the whole volume. PSNR and SSIM use the configured target span. Keep that span fixed across methods and compare only compatible intensity scales. See also the [standalone evaluation scripts](../evaluation/README.md).
