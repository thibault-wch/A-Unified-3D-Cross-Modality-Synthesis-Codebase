"""Single-channel 3D predictors. Diffusion takes a noisy target and a clean source."""
import math

import torch
from torch import nn
import torch.nn.functional as F


BACKBONES = ("unet", "resunet", "transunet")
TRANSFORMERS = ("dit", "mamdit-lite")
FAMILIES = {"cnn": BACKBONES, "gan": BACKBONES, "diffusion": ("unet", *TRANSFORMERS)}
GAN_METHODS = ("pix2pix", "cyclegan", "sharegan")


class SwitchNorm(nn.Module):
    """Shared features for both directions, with AdaIN on the reverse path."""
    def __init__(self, channels):
        super().__init__()
        self.adapt = nn.InstanceNorm3d(channels, affine=True)

    def forward(self, x, alpha):
        return torch.lerp(x, self.adapt(x), alpha)


class Position3D(nn.Module):
    """Learn an independent coordinate embedding on each NIfTI voxel axis."""
    def __init__(self, grid, dim):
        super().__init__()
        x, y, z = grid
        self.x = nn.Parameter(torch.randn(1, x, 1, 1, dim) * .01)
        self.y = nn.Parameter(torch.randn(1, 1, y, 1, dim) * .01)
        self.z = nn.Parameter(torch.randn(1, 1, 1, z, dim) * .01)

    def forward(self, features):
        position = self.x + self.y + self.z
        if features.shape[-3:] != position.shape[1:4]:
            raise ValueError("Unexpected 3D token grid")
        return features.flatten(2).transpose(1, 2) + position.flatten(1, 3)


class TransformerBridge(nn.Module):
    def __init__(self, dim, patch):
        super().__init__()
        self.position = Position3D((patch // 8,) * 3, dim)
        self.layers = nn.Sequential(
            nn.TransformerEncoderLayer(dim, 8, dim*4, dropout=0., activation="gelu", batch_first=True, norm_first=True),
            nn.TransformerEncoderLayer(dim, 8, dim*4, dropout=0., activation="gelu", batch_first=True, norm_first=True),
            nn.LayerNorm(dim))

    def forward(self, x):
        tokens = self.position(x)
        return self.layers(tokens).transpose(1, 2).reshape_as(x)


def time_features(t, width):
    freq = torch.exp(-math.log(10000) * torch.arange(width // 2, device=t.device) / (width // 2))
    phase = t[:, None] * freq
    return torch.cat([phase.cos(), phase.sin()], dim=1)


class Block(nn.Module):
    def __init__(self, cin, cout, residual):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(4, cout), nn.SiLU(),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(4, cout))
        self.skip = None
        if residual:
            self.skip = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, 1)

    def forward(self, x):
        h = self.layers(x)
        return F.silu(h if self.skip is None else h + self.skip(x))


class UNet(nn.Module):
    def __init__(self, width, model, patch, diffusion=False, shared=False, channels=1):
        super().__init__()
        self.width = width
        residual = model == "resunet" or diffusion
        sizes = [width * (2 ** i) for i in range(4)]
        incoming = [2 * channels if diffusion else 1, *sizes[:-1]]
        self.down = nn.ModuleList(Block(i, o, residual) for i, o in zip(incoming, sizes))
        self.up = nn.ModuleList(nn.ConvTranspose3d(2*s, s, 2, 2) for s in sizes[:-1][::-1])
        self.decode = nn.ModuleList(Block(2*s, s, residual) for s in sizes[:-1][::-1])
        self.out = nn.Conv3d(width, channels, 1)
        self.bridge = TransformerBridge(sizes[-1], patch) if model == "transunet" else nn.Identity()
        self.switches = nn.ModuleList(SwitchNorm(s) for s in sizes + sizes[:-1][::-1]) if shared else None
        if diffusion:
            self.time = nn.Sequential(nn.Linear(width, 4*width), nn.SiLU())
            self.biases = nn.ModuleList(nn.Linear(4*width, s) for s in sizes + sizes[:-1][::-1])

    def forward(self, x, t=None, alpha=0.0):
        if t is not None:
            emb = self.time(time_features(t, self.width))
        skips = []
        for i, block in enumerate(self.down):
            x = block(F.max_pool3d(x, 2) if i else x)
            if t is not None:
                x = x + self.biases[i](emb)[:, :, None, None, None]
            if self.switches is not None:
                x = self.switches[i](x, alpha)
            if i < 3:
                skips.append(x)
        x = self.bridge(x)
        for i, (up, block) in enumerate(zip(self.up, self.decode), 4):
            x = block(torch.cat([up(x), skips.pop()], dim=1))
            if t is not None:
                x = x + self.biases[i](emb)[:, :, None, None, None]
            if self.switches is not None:
                x = self.switches[i](x, alpha)
        out = self.out(x)
        return out if t is not None else out.tanh()


class DiTBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))
        self.modulate = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6*dim))
        nn.init.zeros_(self.modulate[-1].weight)
        nn.init.zeros_(self.modulate[-1].bias)

    def forward(self, x, emb):
        a, b, g, c, d, h = self.modulate(emb[:, None]).chunk(6, dim=-1)
        q = self.norm(x) * (1 + a) + b
        x = x + g * self.attn(q, q, q, need_weights=False)[0]
        return x + h * self.mlp(self.norm(x) * (1 + c) + d)


class DiT(nn.Module):
    def __init__(self, patch, dim, token, *, lite=False, channels=1, classes=0):
        super().__init__()
        self.dim = dim
        # Two groups project state and source independently, concatenating
        # their dim/2 features in channel order before tokenization.
        self.embed = nn.Conv3d(2 * channels, dim, kernel_size=token, stride=token, groups=2 if lite else 1)
        if classes:
            self.tracer_embed = nn.Embedding(classes, dim)
            self.style = nn.Linear(dim, 2 * dim)
            nn.init.normal_(self.tracer_embed.weight, std=.02)
        self.position = Position3D(tuple(patch // size for size in token), dim)
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(DiTBlock(dim) for _ in range(9 if lite else 8))
        self.skip_logits = nn.Parameter(torch.zeros(4)) if lite else None
        self.norm = nn.LayerNorm(dim)
        self.out = nn.ConvTranspose3d(dim, channels, kernel_size=token, stride=token)

    def forward(self, x, t, tracer=None):
        x = self.embed(x)
        shape = x.shape
        x = self.position(x)
        emb = self.time(time_features(t, self.dim))
        if hasattr(self, "tracer_embed"):
            if tracer is None or tracer.shape != (x.size(0),):
                raise ValueError("Expected one tracer index per subject")
            label = self.tracer_embed(tracer)
            emb = emb + label
            # AdaIN across each subject's spatial tokens, independently per channel.
            scale, shift = self.style(label).unsqueeze(1).chunk(2, dim=-1)
            var, mean = torch.var_mean(x, dim=1, unbiased=False, keepdim=True)
            x = (x - mean) * torch.rsqrt(var + 1e-5) * (1 + scale) + shift
        elif tracer is not None:
            raise ValueError("This checkpoint has no tracer embedding")
        # Lite pairs blocks 0..3 with 8..5 around a single middle block.
        skips = []
        middle = len(self.blocks) // 2
        for i, block in enumerate(self.blocks):
            if self.skip_logits is not None and i > middle:
                gate = self.skip_logits[i - middle - 1].sigmoid().to(x.dtype)
                x = torch.lerp(skips.pop(), x, gate)
            x = block(x, emb)
            if self.skip_logits is not None and i < middle:
                skips.append(x)
        x = self.norm(x).transpose(1, 2).reshape(shape)
        return self.out(x)


def patchgan(width, cin):
    layers = []
    for cout in (width, 2*width, 4*width):
        layers.append(nn.Conv3d(cin, cout, 4, 2, 1))
        if cin > 2:
            layers.append(nn.GroupNorm(4, cout))
        layers.append(nn.LeakyReLU(0.2))
        cin = cout
    return nn.Sequential(*layers, nn.Conv3d(cin, 1, 3, padding=1))


class CycleGenerators(nn.Module):
    def __init__(self, width, model, patch):
        super().__init__()
        self.ab = UNet(width, model, patch)
        self.ba = UNet(width, model, patch)

    def forward(self, x, t=None, alpha=0.0):
        return self.ab(x) if alpha == 0 else self.ba(x)


def build(family, model, patch=64, width=None, method=None, token=None, latent=False, classes=0):
    if classes and model != "mamdit-lite":
        raise ValueError("Tracer conditioning requires mamdit-lite")
    if model not in FAMILIES.get(family, ()):
        raise ValueError(f"Unsupported model {family}/{model}. Choices: {FAMILIES}")
    if patch < 16 or patch % 8:
        raise ValueError("Patch side must be a multiple of 8 and at least 16")
    channels = 1
    if latent:
        from .latent import CHANNELS, FACTOR
        if family != "diffusion" or patch % (FACTOR * 8):
            raise ValueError("Latent diffusion requires a voxel window divisible by 64")
        patch //= FACTOR
        channels = CHANNELS
    if width is None:
        width = 512 if model in TRANSFORMERS else 80
    if width < 8 or width % 8:
        raise ValueError("Width must be a positive multiple of 8")
    if family == "gan":
        if method not in GAN_METHODS:
            raise ValueError(f"Choose a GAN method from {GAN_METHODS}")
        if method == "pix2pix":
            return UNet(width, model, patch), patchgan(width, 2)
        net = (CycleGenerators(width, model, patch) if method == "cyclegan"
               else UNet(width, model, patch, shared=True))
        return net, nn.ModuleList([patchgan(width, 1), patchgan(width, 1)])
    if method is not None:
        raise ValueError("--method is only used with GANs")
    if model in TRANSFORMERS:
        token = tuple(token or ((2, 2, 2) if latent else (8, 8, 8)))
        if len(token) != 3 or any(size < 1 or patch % size for size in token):
            raise ValueError("Each of the three DiT token sizes must divide the training patch")
        if classes and all(size == patch for size in token):
            raise ValueError("AdaIN requires at least two spatial tokens")
        return DiT(patch, width, token, lite=model == "mamdit-lite", channels=channels, classes=classes), None
    if token is not None:
        raise ValueError("--token only applies to DiT")
    return UNet(width, model, patch, diffusion=family == "diffusion", channels=channels), None
