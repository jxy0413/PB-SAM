"""
PB-SAM core modules:
  - CoarsePriorHead: generates coarse change / boundary logits from shallow difference features
  - PriorToDensePrompt: maps 1-ch logits to 256-ch dense prompt embeddings
  - StructureRefinementDecoder: SAM-inspired promptable mask decoder for refined change/boundary
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoarsePriorHead(nn.Module):
    """
    Lightweight head that takes shallow difference features and predicts
    coarse change logits and coarse boundary logits (both 1-channel).
    """
    def __init__(self, in_channels):
        super().__init__()
        mid = max(in_channels // 2, 32)
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid),
            nn.SiLU(inplace=True),
        )
        self.chg_head = nn.Conv2d(mid, 1, 1)
        self.bd_head = nn.Conv2d(mid, 1, 1)

    def forward(self, diff_feat):
        """
        diff_feat: (B, C, H_s, W_s)  — shallow difference feature
        Returns: L_chg (B,1,H_s,W_s), L_bd (B,1,H_s,W_s)  — logits (no sigmoid)
        """
        x = self.shared(diff_feat)
        return self.chg_head(x), self.bd_head(x)


class PriorToDensePrompt(nn.Module):
    """
    Maps a 1-channel logit map to a 256-channel dense prompt embedding
    aligned with SAM image embedding spatial size.
    """
    def __init__(self, embed_dim=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(1, embed_dim // 4, 1, bias=False),
            nn.GroupNorm(4, embed_dim // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim // 4, embed_dim, 1, bias=False),
            nn.GroupNorm(8, embed_dim),
        )

    def forward(self, logit, target_size):
        """
        logit: (B, 1, H, W)
        target_size: (H_e, W_e) — spatial size of SAM image embedding
        Returns: (B, 256, H_e, W_e)
        """
        x = F.interpolate(logit, size=target_size, mode='bilinear', align_corners=False)
        return self.proj(x)


class StructureRefinementDecoder(nn.Module):
    """
    Lightweight SAM-inspired promptable mask decoder.
    Fuses bi-temporal image embeddings with dense prompts,
    then progressively upsamples to produce refined change & boundary masks.
    """
    def __init__(self, embed_dim=256):
        super().__init__()
        # project concatenated bi-temporal embeddings to embed_dim
        self.img_proj = nn.Sequential(
            nn.Conv2d(embed_dim * 2, embed_dim, 1, bias=False),
            nn.GroupNorm(8, embed_dim),
            nn.GELU(),
        )

        # fuse image embedding with dense prompt
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 2, embed_dim, 1, bias=False),
            nn.GroupNorm(8, embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, embed_dim),
            nn.GELU(),
        )

        # lightweight self-attention at low resolution for global context
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim, 8, batch_first=True)

        # progressive upsampling: 16 -> 32 -> 64 -> 128
        self.up1 = _UpBlock(embed_dim, 128)
        self.up2 = _UpBlock(128, 64)
        self.up3 = _UpBlock(64, 32)

        # dual output heads (at 128x128, bilinear to full resolution outside)
        self.chg_out = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 1))
        self.bd_out  = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 1))

    def forward(self, img_embed_a, img_embed_b, dense_prompt_chg, dense_prompt_bd, out_size):
        """
        img_embed_a/b : (B, 256, H_e, W_e)  — per-image TinyViT neck outputs (before check_channels)
        dense_prompt_* : (B, 256, H_e, W_e)
        out_size       : (H, W) target output spatial size
        Returns: P_ref_chg (B,1,H,W), P_ref_bd (B,1,H,W) — logits
        """
        img_feat = self.img_proj(torch.cat([img_embed_a, img_embed_b], dim=1))

        ref_chg = self._decode_one(img_feat, dense_prompt_chg, out_size)
        ref_bd  = self._decode_one(img_feat, dense_prompt_bd, out_size)

        return self.chg_out(ref_chg), self.bd_out(ref_bd)

    def _decode_one(self, img_feat, prompt, out_size):
        B, C, H_e, W_e = img_feat.shape
        x = self.fuse(torch.cat([img_feat, prompt], dim=1))

        # self-attention
        tokens = x.flatten(2).permute(0, 2, 1)               # (B, N, C)
        tokens = tokens + self.self_attn(self.attn_norm(tokens),
                                         self.attn_norm(tokens),
                                         self.attn_norm(tokens))[0]
        x = tokens.permute(0, 2, 1).view(B, C, H_e, W_e)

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
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.up(x)
