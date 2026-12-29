"""Training objectives and tiled, full-volume inference."""
from functools import partial

from monai.inferers import sliding_window_inference

import torch
from torch.nn import functional as F


def condition(state, source):
    """Concatenate the target state and fixed source along channels."""
    if state.shape != source.shape or state.ndim != 5:
        raise ValueError("Conditioning needs matching [B, C, X, Y, Z] tensors")
    return torch.cat((state, source), dim=1)


def schedule(device):
    # alpha_bar[t] for a 1000-step linear DDPM.
    return (1 - torch.linspace(1e-4, .02, 1000, device=device)).cumprod(0)


def update(loss, optimizer):
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def cycle_batch(net, critics, opt, opt_d, x, y, cfg):
    da, db = critics
    fake_y, fake_x = net(x, alpha=0.), net(y, alpha=1.)
    d_loss = ((da(x)-1).square().mean() + da(fake_x.detach()).square().mean()
              + (db(y)-1).square().mean() + db(fake_y.detach()).square().mean()) / 2
    update(d_loss, opt_d)
    critics.requires_grad_(False)
    adv = (db(fake_y)-1).square().mean() + (da(fake_x)-1).square().mean()
    cycle = F.l1_loss(net(fake_y, alpha=1.), x) + F.l1_loss(net(fake_x, alpha=0.), y)
    loss = adv + cfg["cycle"] * cycle
    stats = dict(adversarial=adv.item(), cycle=cycle.item(), discriminator=d_loss.item())
    if cfg["pairing"] == "paired":
        direct = (F.l1_loss(fake_y, y) + F.l1_loss(fake_x, x)) / 2
        loss = loss + cfg["l1"] * direct
        stats["paired_l1"] = direct.item()
    if cfg["identity"]:
        identity = F.l1_loss(net(x, alpha=1.), x) + F.l1_loss(net(y, alpha=0.), y)
        stats["identity"] = identity.item()
        loss = loss + cfg["identity"] * identity
    update(loss, opt)
    critics.requires_grad_(True)
    return stats


def train_batch(net, disc, opt, opt_d, x, y, alpha, cfg, tracer=None):
    if cfg["method"] in ("cyclegan", "sharegan"):
        return cycle_batch(net, disc, opt, opt_d, x, y, cfg)
    if cfg.get("vae"):
        with torch.no_grad():
            x = net.vae.encode(x)[0]
            y = net.vae.encode_stage_2_inputs(y)
    if tracer is not None:
        net = partial(net, tracer=tracer)
    if cfg["objective"] == "flow":
        t = torch.rand(x.size(0), device=x.device)
        noise = torch.randn_like(y)
        path = torch.lerp(noise, y, t.view(-1, 1, 1, 1, 1))
        velocity = net(condition(path, x), t * 1000)
        loss = F.mse_loss(velocity, y - noise)
        update(loss, opt)
        return {"velocity_mse": loss.item()}
    if alpha is not None:
        t = torch.randint(len(alpha), (x.size(0),), device=x.device)
        a = alpha[t].view(-1, 1, 1, 1, 1)
        noise = torch.randn_like(y)
        noisy = a.sqrt() * y + (1-a).sqrt() * noise
        loss = F.mse_loss(net(condition(noisy, x), t), noise)
        update(loss, opt)
        return {"noise_mse": loss.item()}

    pred = net(x)
    loss = F.l1_loss(pred, y)
    stats = {"l1": loss.item()}
    if disc is not None:
        real = disc(torch.cat([x, y], 1))
        fake = disc(torch.cat([x, pred.detach()], 1))
        d_loss = (F.softplus(-real).mean() + F.softplus(fake).mean()) / 2
        update(d_loss, opt_d)
        disc.requires_grad_(False)
        adv = F.softplus(-disc(torch.cat([x, pred], 1))).mean()
        loss = cfg["l1"] * loss + adv
        stats.update(discriminator=d_loss.item(), adversarial=adv.item())
    update(loss, opt)
    if disc is not None:
        disc.requires_grad_(True)
    return stats


def tiled(net, inputs, patch, t=None):
    return sliding_window_inference(
        inputs, (patch,) * 3, sw_batch_size=1, predictor=lambda tile: net(tile, t).contiguous(),
        overlap=0.5, mode="gaussian", padding_mode="replicate")


def flow_sample(net, x, y, patch, steps, sampler):
    def velocity(state, i):
        t = x.new_tensor([1000 * i / steps])
        return tiled(net, condition(state, x), patch, t)

    for i in range(steps):
        v = velocity(y, i)
        proposal = y + v / steps
        if sampler == "heun":
            y = y + (v + velocity(proposal, i+1)) / (2 * steps)
        else:
            y = proposal
    return y


@torch.inference_mode()
def predict(net, source, cfg, steps, seed, sampler=None, tracer=None):
    net.eval()
    denoiser = net
    if cfg.get("tracers"):
        from .data import TRACERS
        if tracer not in cfg["tracers"]:
            raise ValueError(f"Select a trained tracer from {cfg['tracers']}")
        label = torch.tensor([TRACERS.index(tracer)], device=source.device)
        denoiser = partial(net, tracer=label)
    elif tracer is not None:
        raise ValueError("This checkpoint was trained without tracer labels")
    x = source[None]
    p = cfg["patch"]
    if cfg["family"] == "diffusion":
        flow = cfg["objective"] == "flow"
        sampler = sampler or ("heun" if flow else "ddim")
        if sampler not in (("euler", "heun") if flow else ("ddim",)):
            raise ValueError("Use euler/heun for flow or ddim for DDPM")
        if not 1 <= steps <= 1000:
            raise ValueError("Sampling requires 1–1000 steps")
        if cfg.get("vae"):
            from .latent import FACTOR
            shape = x.shape[2:]
            pads = [v for n in reversed(shape) for v in (0, max(p, ((n+FACTOR-1)//FACTOR)*FACTOR)-n)]
            x = F.pad(x, pads, mode="replicate")
            x = tiled(lambda tile, _: net.vae.encode(tile)[0], x, p)
            p //= FACTOR
        rng = torch.Generator(device=x.device).manual_seed(seed)
        y = torch.randn(x.shape, device=x.device, generator=rng)
        if flow:
            y = flow_sample(denoiser, x, y, p, steps, sampler)
        else:
            alpha = schedule(x.device)
            times = torch.linspace(len(alpha)-1, 0, steps).round().long().tolist()
            # One full-volume noise field. Blend epsilon before each deterministic DDIM step.
            for i, j in zip(times, times[1:] + [-1]):
                a = alpha[i]
                b = alpha[j] if j >= 0 else alpha.new_tensor(1.)
                t = torch.tensor([i], device=x.device)
                eps = tiled(denoiser, condition(y, x), p, t)
                clean = (y - (1-a).sqrt()*eps) / a.sqrt()
                if not cfg.get("vae"):
                    clean = clean.clamp(-1, 1)
                y = b.sqrt()*clean + (1-b).sqrt()*eps
        if cfg.get("vae"):
            y = tiled(lambda tile, _: net.vae.decode_stage_2_outputs(tile), y, p)
            y = y[:, :, :shape[0], :shape[1], :shape[2]]
    else:
        if sampler:
            raise ValueError("Samplers apply only to diffusion or flow")
        y = tiled(net, x, p)
    lo, hi = cfg["target_range"]
    if not torch.isfinite(y).all():
        raise FloatingPointError("Non-finite prediction")
    return (y[0].clamp(-1, 1) + 1) * ((hi-lo)/2) + lo
