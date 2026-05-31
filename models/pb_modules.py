"""
PB-SAM core modules.

The default arguments reproduce the current PB-SAM behavior. Lightweight
arguments are used by the v1-v5 variants to reduce parameters and FLOPs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_norm(num_channels, max_groups=8):
    groups = min(max_groups, num_channels)
    while num_channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size, padding=padding,
                      groups=in_channels, bias=False),
            _group_norm(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            _group_norm(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FeatureAdapter(nn.Module):
    """Lightweight adapter used when the auxiliary MOAT branch is removed."""

    def __init__(self, channels):
        super().__init__()
        self.adapter = DepthwiseSeparableConv(channels, channels)

    def forward(self, x):
        return x + self.adapter(x)


class CoarsePriorHead(nn.Module):
    """
    Predict coarse change and boundary logits from shallow difference features.

    When lightweight=True, a depthwise separable shared stem and one joint
    two-channel head are used for V2+ variants.
    """

    def __init__(self, in_channels, lightweight=False):
        super().__init__()
        self.lightweight = lightweight
        if lightweight:
            mid = max(in_channels // 4, 16)
            self.shared = DepthwiseSeparableConv(in_channels, mid)
            self.joint_head = nn.Conv2d(mid, 2, 1)
        else:
            mid = max(in_channels // 2, 32)
            self.shared = nn.Sequential(
                nn.Conv2d(in_channels, mid, 3, padding=1, bias=False),
                _group_norm(mid),
                nn.SiLU(inplace=True),
            )
            self.chg_head = nn.Conv2d(mid, 1, 1)
            self.bd_head = nn.Conv2d(mid, 1, 1)

    def forward(self, diff_feat):
        x = self.shared(diff_feat)
        if self.lightweight:
            logits = self.joint_head(x)
            return logits[:, 0:1], logits[:, 1:2]
        return self.chg_head(x), self.bd_head(x)


class PriorToDensePrompt(nn.Module):
    """Map a 1-channel logit map to a dense prompt embedding."""

    def __init__(self, embed_dim=256, lightweight=False):
        super().__init__()
        hidden = max(embed_dim // 4, 16)
        if lightweight:
            self.proj = nn.Sequential(
                nn.Conv2d(1, hidden, 1, bias=False),
                _group_norm(hidden, max_groups=4),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
                _group_norm(hidden, max_groups=4),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, embed_dim, 1, bias=False),
                _group_norm(embed_dim),
            )
        else:
            self.proj = nn.Sequential(
                nn.Conv2d(1, hidden, 1, bias=False),
                _group_norm(hidden, max_groups=4),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, embed_dim, 1, bias=False),
                _group_norm(embed_dim),
            )

    def forward(self, logit, target_size):
        x = F.interpolate(logit, size=target_size, mode='bilinear', align_corners=False)
        return self.proj(x)


class StructureRefinementDecoder(nn.Module):
    """
    Prompt-conditioned structural decoder for refined change/boundary logits.

    img_dim is the channel count of MobileSAM/TinyViT image embeddings.
    embed_dim controls the decoder hidden width; v3+ uses 128 by default.
    """

    def __init__(self, img_dim=256, embed_dim=256, prompt_dim=None, num_heads=None, lightweight=False):
        super().__init__()
        prompt_dim = prompt_dim or embed_dim
        num_heads = num_heads or max(1, embed_dim // 32)

        self.img_proj = nn.Sequential(
            nn.Conv2d(img_dim * 2, embed_dim, 1, bias=False),
            _group_norm(embed_dim),
            nn.GELU(),
        )
        self.prompt_proj = nn.Identity() if prompt_dim == embed_dim else nn.Sequential(
            nn.Conv2d(prompt_dim, embed_dim, 1, bias=False),
            _group_norm(embed_dim),
            nn.GELU(),
        )

        if lightweight:
            self.fuse = nn.Sequential(
                nn.Conv2d(embed_dim * 2, embed_dim, 1, bias=False),
                _group_norm(embed_dim),
                nn.GELU(),
                nn.Conv2d(embed_dim, embed_dim, 3, padding=1, groups=embed_dim, bias=False),
                _group_norm(embed_dim),
                nn.GELU(),
                nn.Conv2d(embed_dim, embed_dim, 1, bias=False),
                _group_norm(embed_dim),
                nn.GELU(),
            )
        else:
            self.fuse = nn.Sequential(
                nn.Conv2d(embed_dim * 2, embed_dim, 1, bias=False),
                _group_norm(embed_dim),
                nn.GELU(),
                nn.Conv2d(embed_dim, embed_dim, 3, padding=1, bias=False),
                _group_norm(embed_dim),
                nn.GELU(),
            )

        self.attn_norm = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        c1 = max(embed_dim // 2, 32)
        c2 = max(embed_dim // 4, 16)
        c3 = max(embed_dim // 8, 16)
        self.up1 = _UpBlock(embed_dim, c1)
        self.up2 = _UpBlock(c1, c2)
        self.up3 = _UpBlock(c2, c3)

        head_ch = max(c3 // 2, 8)
        self.chg_out = nn.Sequential(
            nn.Conv2d(c3, head_ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(head_ch, 1, 1),
        )
        self.bd_out = nn.Sequential(
            nn.Conv2d(c3, head_ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(head_ch, 1, 1),
        )

    def forward(self, img_embed_a, img_embed_b, dense_prompt_chg, dense_prompt_bd, out_size):
        img_feat = self.img_proj(torch.cat([img_embed_a, img_embed_b], dim=1))
        ref_chg = self._decode_one(img_feat, dense_prompt_chg, out_size)
        ref_bd = self._decode_one(img_feat, dense_prompt_bd, out_size)
        return self.chg_out(ref_chg), self.bd_out(ref_bd)

    def _decode_one(self, img_feat, prompt, out_size):
        b, c, h_e, w_e = img_feat.shape
        prompt = self.prompt_proj(prompt)
        x = self.fuse(torch.cat([img_feat, prompt], dim=1))

        tokens = x.flatten(2).permute(0, 2, 1)
        norm_tokens = self.attn_norm(tokens)
        tokens = tokens + self.self_attn(norm_tokens, norm_tokens, norm_tokens)[0]
        x = tokens.permute(0, 2, 1).view(b, c, h_e, w_e)

        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        if x.shape[2:] != out_size:
            x = F.interpolate(x, size=out_size, mode='bilinear', align_corners=False)
        return x


class _UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
            _group_norm(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.up(x)
