"""Command-line interface for the three synthesis families."""
import argparse
import math
from pathlib import Path

import torch

from .models import BACKBONES, FAMILIES, GAN_METHODS, TRANSFORMERS, build


def list_models():
    print("family     method      model        G params     D params    G MiB (fp32)")
    for family, models in FAMILIES.items():
        for method in GAN_METHODS if family == "gan" else [None]:
            for model in models:
                with torch.device("meta"):
                    net, disc = build(family, model, method=method, latent=family == "diffusion")
                g = sum(p.numel() for p in net.parameters() if p.requires_grad)
                d = sum(p.numel() for p in disc.parameters() if p.requires_grad) if disc else 0
                print(f"{family:10} {method or '-':11} {model:10} {g:12,d} {d:12,d} {g/2**18:10.2f}")


def parse(argv=None):
    parser = argparse.ArgumentParser(prog="python -m synthesis", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="List default networks and trainable sizes")
    train = commands.add_parser("train")
    vae = commands.add_parser("train-vae")
    vae.add_argument("--adv-weight", type=float, default=0.)
    vae.add_argument("--perceptual-weight", type=float, default=0.)
    vae.add_argument("--adv-warmup", type=int, default=0, help="Epochs before adversarial training")
    train.add_argument("--vae", help="Frozen shared 3D VAE checkpoint for diffusion")
    train.add_argument("--family", choices=FAMILIES, required=True)
    train.add_argument("--pairing", choices=("paired", "unpaired"))
    train.add_argument("--method", choices=GAN_METHODS)
    train.add_argument("--model", default="unet", choices=BACKBONES + TRANSFORMERS)
    train.add_argument("--objective", choices=("ddpm", "flow"))
    train.add_argument("--token", type=int, nargs=3, metavar=("X", "Y", "Z"),
                       help="DiT token size in latent cells (default 2 2 2)")
    train.add_argument("--width", type=int, help="Override default channels or DiT hidden dimension")
    train.add_argument("--l1", type=float, default=100.)
    train.add_argument("--cycle", type=float, default=10.)
    train.add_argument("--identity", type=float, default=5.)
    train.add_argument("--steps", type=int, default=20, help="Validation sampling steps")
    for command in (vae, train):
        command.add_argument("--augment", action="store_true", help="MONAI random flip and 3D affine")
        command.add_argument("--patch", type=int, default=64)
        command.add_argument("--batch", type=int, default=1)
        command.add_argument("--lr", type=float, default=1e-4)
        command.add_argument("--target-range", type=float, nargs=2, default=[0., 2.6], metavar=("MIN", "MAX"))
        command.add_argument("--seed", type=int, default=42)
    resume = commands.add_parser("resume")
    infer = commands.add_parser("infer")
    infer.add_argument("--source", type=Path, required=True)
    from .data import TRACERS
    infer.add_argument("--tracer", choices=TRACERS)
    infer.add_argument("--seed", type=int)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--split", choices=("val", "test"), default="test")
    for cmd in (vae, train, resume, infer, evaluate):
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if cmd != infer:
            cmd.add_argument("--manifest", type=Path, required=True)
        if cmd not in (train, vae):
            cmd.add_argument("--checkpoint", type=Path, required=True)
        if cmd != resume:
            cmd.add_argument("--out", type=Path, required=True)
        if cmd in (vae, train, resume):
            cmd.add_argument("--epochs", type=int, required=True, help="Total epochs including completed epochs")
            cmd.add_argument("--workers", type=int, default=0)
        else:
            cmd.add_argument("--sampler", choices=("ddim", "euler", "heun"))
            cmd.add_argument("--steps", type=int)
    args = parser.parse_args(argv)
    if getattr(args, "steps", None) is not None and not 1 <= args.steps <= 1000:
        parser.error("--steps must be between 1 and 1000")
    if args.command in ("train", "train-vae"):
        lo, hi = args.target_range
        if not lo < hi or not math.isfinite(hi-lo) or args.batch < 1 or args.lr <= 0 or args.epochs < 1:
            parser.error("Invalid target range, batch size, epochs or learning rate")
        if args.patch < 16 or args.patch % 8:
            parser.error("--patch must be a multiple of 8 and at least 16")
    if args.command == "train-vae":
        if args.adv_warmup < 0 or not all(math.isfinite(w) and w >= 0 for w in (args.adv_weight, args.perceptual_weight)):
            parser.error("VAE loss weights and warmup must be nonnegative")
        if args.adv_weight and args.adv_warmup >= args.epochs:
            parser.error("Adversarial warmup must finish before training ends")
        if args.perceptual_weight and args.patch < 32:
            parser.error("SqueezeNet perceptual loss needs --patch >= 32")
    if args.command == "train":
        if bool(args.vae) != (args.family == "diffusion"):
            parser.error("--vae is required for diffusion only")
        if args.vae and args.patch % 64:
            parser.error("Latent diffusion requires --patch divisible by 64")
        if args.token and args.model not in TRANSFORMERS:
            parser.error("--token is only available for dit and mamdit-lite")
        if args.model not in FAMILIES[args.family]:
            parser.error(f"Choose from {FAMILIES[args.family]} for {args.family}")
        if args.family == "gan":
            args.method = args.method or "pix2pix"
        elif args.method:
            parser.error("--method requires --family gan")
        if args.family == "diffusion":
            args.objective = args.objective or "ddpm"
        elif args.objective:
            parser.error("--objective requires --family diffusion")
        bidirectional = args.method in ("cyclegan", "sharegan")
        args.pairing = args.pairing or ("unpaired" if bidirectional else "paired")
        if not bidirectional and args.pairing == "unpaired":
            parser.error("Unpaired data requires CycleGAN or ShareGAN")
        if min(args.l1, args.cycle, args.identity) < 0:
            parser.error("Invalid loss weight")
    return args


def main(argv=None):
    args = parse(argv)
    if args.command == "models":
        return list_models()
    if args.command == "train-vae":
        from .latent import train_vae
        return train_vae(args)
    from .engine import run
    run(args)


if __name__ == "__main__":
    main()
