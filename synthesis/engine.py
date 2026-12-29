"""Train on patches, select checkpoints on full volumes, and export NIfTI."""
import csv
import hashlib
import json
import math
from pathlib import Path

import nibabel as nib
import torch
from monai.data import DataLoader

from evaluation.metrics import scores, report
from .data import TRACERS, TracerPatches, Patches, UnpairedPatches, manifest, check_images, source_tensor, volume, save_prediction
from .methods import predict, schedule, train_batch
from .models import build


def networks(cfg):
    net, disc = build(latent=bool(cfg.get("vae")), classes=len(TRACERS) if cfg.get("tracers") else 0,
                      **{k: cfg[k] for k in ("family", "method", "model", "patch", "width", "token")})

    if cfg.get("vae"):
        from .latent import autoencoder
        net.vae = autoencoder()
    return net, disc


def save_state(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate(net, pairs, cfg, device, steps, sampler=None, output=None):
    lo, hi = cfg["target_range"]
    rows = []
    for i, pair in enumerate(pairs):
        src, dst = check_images(pair)
        pred = predict(net, source_tensor(src).to(device), cfg, steps, cfg["seed"] + i, sampler, pair.tracer)
        truth = volume(dst).to(device)
        rows.append(dict(case=i, subject_id=pair.subject, **scores(truth-lo, pred-lo, hi-lo)))
        if pair.tracer:
            rows[-1]["tracer"] = pair.tracer
        if output:
            save_prediction(src, pred, output / f"{i:05d}.nii.gz")
    if not rows:
        raise ValueError("No paired cases in requested split")
    if output:
        for name in cfg.get("tracers", []):
            subset = [r for r in rows if r["tracer"] == name]
            if subset:
                report(subset, output, name)
    return report(rows, output)


def train(cfg, path, out, epochs, device, workers, state=None):
    torch.manual_seed(cfg["seed"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    unpaired = cfg["pairing"] == "unpaired"
    splits = manifest(path, unpaired)
    if not splits["train"] or not splits["val"]:
        raise ValueError("Training needs train rows and a separate paired val split")
    if state is not None and state["manifest_sha"] != digest:
        raise ValueError("Manifest changed since checkpoint")
    for pair in splits["val"]:
        check_images(pair)
    dataset_type = UnpairedPatches if unpaired else Patches
    if any(p.tracer for split in splits.values() for p in split):
        if cfg["model"] != "mamdit-lite":
            raise ValueError("Use mamdit-lite for a tracer-labelled manifest")
        names = {p.tracer for p in splits["train"]}
        if None in names or any(p.tracer not in names for split in splits.values() for p in split):
            raise ValueError("Every row needs a tracer represented in training")
        cfg["tracers"] = [name for name in TRACERS if name in names]
        dataset_type = TracerPatches
    dataset = dataset_type(
        splits["train"], cfg["patch"], cfg["target_range"], cfg["augment"], cfg["seed"])
    loader = DataLoader(dataset, batch_size=cfg["batch"], shuffle=True, num_workers=workers)
    net, disc = networks(cfg)
    if cfg.get("vae") and state is None:
        weights = torch.load(cfg["vae"], map_location="cpu", weights_only=True)
        if weights["target_range"] != cfg["target_range"]:
            raise ValueError("Use the same --target-range as VAE training")
        net.vae.load_state_dict(weights["vae"])
        del weights
    net.to(device)
    opt = torch.optim.Adam((p for p in net.parameters() if p.requires_grad), lr=cfg["lr"])
    opt_d = None
    if disc is not None:
        disc.to(device)
        opt_d = torch.optim.Adam(disc.parameters(), lr=cfg["lr"], betas=(.5, .999))
    alpha = schedule(device) if cfg["objective"] == "ddpm" else None
    history, best = [], math.inf
    out.mkdir(exist_ok=True, parents=True)
    if state is not None:
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        if disc is not None:
            disc.load_state_dict(state["disc"])
            opt_d.load_state_dict(state["opt_d"])
        history, best = state["history"], state["best"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
    elif any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty. Use resume or a new output directory.")
    if epochs <= len(history):
        raise ValueError("--epochs must exceed completed epochs")
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for epoch in range(len(history)+1, epochs+1):
        dataset.transform.set_random_state(seed=(cfg["seed"] + epoch) % (2**32))
        net.train()
        if cfg.get("vae"):
            net.vae.eval()
        sums = {}
        for x, y, *labels in loader:
            tracer = labels[0].to(device) if labels else None
            losses = train_batch(net, disc, opt, opt_d, x.to(device), y.to(device), alpha, cfg, tracer)
            for name, loss in losses.items():
                sums[name] = sums.get(name, 0.) + loss*x.size(0)
        scores = evaluate(net, splits["val"], cfg, device, cfg["steps"])
        row = {"epoch": epoch, **{k: v/len(dataset) for k, v in sums.items()},
               **{"val_"+k: v for k, v in scores.items()}}
        history.append(row)
        print(row, flush=True)
        weights = dict(net=net.state_dict(), config=cfg, epoch=epoch)
        if scores["mae"] < best:
            best = scores["mae"]
            save_state(out / "best.pt", weights)
        latest = dict(**weights, opt=opt.state_dict(), best=best, history=history,
                      rng=torch.get_rng_state(), manifest_sha=digest)
        if device.type == "cuda":
            latest["cuda_rng"] = torch.cuda.get_rng_state(device)
        if disc is not None:
            latest.update(disc=disc.state_dict(), opt_d=opt_d.state_dict())
        save_state(out / "last.pt", latest)
        write_csv(out / "history.csv", history)


def run(args):
    device = torch.device(args.device)
    if args.command == "train":
        cfg = {k: v for k, v in vars(args).items()
               if k not in ("command", "device", "manifest", "out", "epochs", "workers")}
        return train(cfg, args.manifest, args.out, args.epochs, device, args.workers)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if args.command == "resume":
        if "opt" not in state:
            raise ValueError("Use last.pt to resume")
        return train(cfg, args.manifest, args.checkpoint.parent, args.epochs, device, args.workers, state)
    net, _ = networks(cfg)
    net.load_state_dict(state["net"])
    del state, _
    net.to(device)
    steps = args.steps or cfg["steps"]
    if args.command == "evaluate":
        pairs = manifest(args.manifest, cfg["pairing"] == "unpaired")[args.split]
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError("Choose an empty evaluation directory")
        print(evaluate(net, pairs, cfg, device, steps, args.sampler, args.out))
    else:
        if args.out.exists():
            raise FileExistsError(args.out)
        src = nib.load(args.source)
        seed = cfg["seed"] if args.seed is None else args.seed
        pred = predict(net, source_tensor(src).to(device), cfg, steps, seed, args.sampler, args.tracer)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_prediction(src, pred, args.out)
