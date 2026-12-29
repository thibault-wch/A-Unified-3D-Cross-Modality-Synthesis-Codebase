"""Shared frozen 3D VAE for diffusion and flow matching."""
import torch
from monai.networks.nets import AutoencoderKL

CHANNELS = 32
FACTOR = 8


def autoencoder():
    return AutoencoderKL(
        spatial_dims=3, in_channels=1, out_channels=1, channels=(16, 64, 96, 32),
        latent_channels=CHANNELS, num_res_blocks=2, norm_num_groups=8,
        attention_levels=(False, False, False, True), include_fc=False,
    ).requires_grad_(False).eval()


def train_vae(args):
    from monai.data import DataLoader
    from .data import manifest, Patches
    from .methods import update

    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(args.seed)
    pairs = manifest(args.manifest)["train"]
    dataset = Patches(pairs, args.patch, args.target_range, args.augment, args.seed)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    vae = autoencoder().requires_grad_(True).train().to(args.device)
    opt = torch.optim.Adam(vae.parameters(), lr=args.lr)
    disc = perceptual = None
    if args.adv_weight:
        from .models import patchgan
        disc = patchgan(32, 1).to(args.device)
        opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(.5, .999))
    if args.perceptual_weight:
        from monai.losses import PerceptualLoss
        perceptual = PerceptualLoss(spatial_dims=3, network_type="squeeze",
                                    is_fake_3d=True, fake_3d_ratio=.2)
        perceptual.to(args.device).requires_grad_(False).eval()
    args.out.mkdir(parents=True)
    for epoch in range(args.epochs):
        total = 0.
        for source, target in loader:
            images = torch.cat((source, target)).to(args.device)
            recon, mu, sigma = vae(images)
            var = sigma.square().clamp_min(1e-12)
            kl = .5 * (mu.square() + var - var.log() - 1).flatten(1).sum(1).mean()
            loss = torch.nn.functional.l1_loss(recon, images) + 1e-6 * kl
            if perceptual is not None:
                loss = loss + args.perceptual_weight * perceptual(recon, images)
            if disc is not None and epoch >= args.adv_warmup:
                # Least-squares PatchGAN. Only the reconstruction receives G gradients.
                disc.requires_grad_(False)
                loss = loss + args.adv_weight * (disc(recon) - 1).square().mean()
            update(loss, opt)
            if disc is not None and epoch >= args.adv_warmup:
                disc.requires_grad_(True)
                real = (disc(images) - 1).square().mean()
                fake = disc(recon.detach()).square().mean()
                update(.5 * (real + fake), opt_d)
            total += loss.item() * len(source)
        print(dict(epoch=epoch+1, loss=total/len(dataset)), flush=True)
        tmp = args.out / "vae.tmp"
        torch.save(dict(vae=vae.state_dict(), target_range=args.target_range,
                        adv_weight=args.adv_weight, adv_warmup=args.adv_warmup,
                        perceptual_weight=args.perceptual_weight), tmp)
        tmp.replace(args.out / "vae.pt")
