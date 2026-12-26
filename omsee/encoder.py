"""Frozen ViT-B/16 encoders that return the patch average after every block."""

import torch
from torch import nn
from torch.nn import functional as F


def block_out(block, x, heads):
    """Output of one CLIP residual block, written out in batch-first form."""
    n, length, width = x.shape
    q, k, v = (z.view(n, length, heads, width // heads).transpose(1, 2)
               for z in F.linear(block.ln_1(x), block.attn.in_proj_weight, block.attn.in_proj_bias).chunk(3, -1))
    attention = (q @ k.transpose(-1, -2) / (width // heads) ** 0.5).softmax(-1)
    x = x + block.attn.out_proj((attention @ v).transpose(1, 2).reshape(n, length, width))
    return x + block.mlp(block.ln_2(x))


def load_clip(device):
    import clip
    return clip.load("ViT-B/16", device="cpu", jit=False)[0].visual.float().to(device).eval()


def clip_embed(visual, x):
    patches = visual.conv1(x).flatten(2).permute(0, 2, 1)
    cls = visual.class_embedding.expand(len(x), 1, -1)
    return visual.ln_pre(torch.cat([cls, patches], 1) + visual.positional_embedding)


@torch.no_grad()
def clip_block_means(visual, x):
    """[N, 3, 224, 224] -> [N, 12, 768], the average patch token after each block (class token excluded)."""
    tokens, means = clip_embed(visual, x), []
    for block in visual.transformer.resblocks:
        tokens = block_out(block, tokens, block.attn.num_heads)
        means.append(tokens[:, 1:].mean(1))
    return torch.stack(means, 1)


@torch.no_grad()
def clip_patches(visual, x, depth):
    """Patch tokens of one image after `depth` blocks, [196, 768]."""
    tokens = clip_embed(visual, x[None])
    for block in list(visual.transformer.resblocks)[:depth]:
        tokens = block_out(block, tokens, block.attn.num_heads)
    return tokens[0, 1:]


class DinoBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(768, 2304)
        self.attn.proj = nn.Linear(768, 768)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(768, 3072)
        self.mlp.fc2 = nn.Linear(3072, 768)

    def forward(self, x):
        n, length, _ = x.shape
        q, k, v = self.attn.qkv(self.norm1(x)).reshape(n, length, 3, 12, 64).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v)
        x = x + self.attn.proj(attended.transpose(1, 2).reshape(n, length, 768))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class DinoViT(nn.Module):
    """Same parameter names as the official DINO ViT-B/16 checkpoint. Expects ImageNet-normalized input."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, 768, 16, 16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, 768))
        self.blocks = nn.ModuleList(DinoBlock() for _ in range(12))
        self.norm = nn.LayerNorm(768, eps=1e-6)

    @torch.no_grad()
    def forward(self, x):
        patches = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.cls_token.expand(len(x), -1, -1), patches], 1) + self.pos_embed
        means = []
        for block in self.blocks:
            tokens = block(tokens)
            means.append(tokens[:, 1:].mean(1))
        return torch.stack(means, 1)
