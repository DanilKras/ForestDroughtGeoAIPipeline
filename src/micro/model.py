from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:
    timm = None

VALID_MODALITY_MODES = (
    "fusion",
    "rgb_only",
    "chm_only",
    "micro_rgb_chm",
    "meso_only",
    "rgb_meso",
)

VALID_MICRO_BACKBONES = (
    "custom_vit",
    "dinov2_vits14",
)


class PatchEmbedding4Ch(nn.Module):
    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 4,
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class CrownPositionalEncoding(nn.Module):
    """
    Centroid-referenced relative positional encoding (Crown-BERT 2026, Section 5.2).
    Encodes token (dx, dy) and radial distance r from the LiDAR-derived crown centroid
    (normalized to [-1, 1] and [0, sqrt(2)]) into micro token embeddings in ADD mode.
    """

    def __init__(self, grid_size: int = 8, embed_dim: int = 128) -> None:
        super().__init__()
        self.grid_size = grid_size
        coords = torch.linspace(-1.0, 1.0, steps=grid_size, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        rr = torch.sqrt(xx * xx + yy * yy)
        rel_grid = torch.stack([xx, yy, rr], dim=-1).reshape(1, grid_size * grid_size, 3)
        self.register_buffer("rel_coords", rel_grid, persistent=False)

        self.cls_radial_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.mlp = nn.Sequential(
            nn.Linear(3, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim),
        )

    def forward(
        self,
        batch_size: int,
        crown_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        coords = self.rel_coords.expand(batch_size, -1, -1)
        if crown_mask is not None:
            mask_bool = crown_mask.reshape(batch_size, -1).bool()
            valid_counts = mask_bool.sum(dim=1, keepdim=True).clamp(min=1).to(coords.dtype)
            mask_f = mask_bool.unsqueeze(-1).to(coords.dtype)
            cx = (coords[:, :, 0:1] * mask_f).sum(dim=1, keepdim=True) / valid_counts.unsqueeze(-1)
            cy = (coords[:, :, 1:2] * mask_f).sum(dim=1, keepdim=True) / valid_counts.unsqueeze(-1)
            dx = coords[:, :, 0:1] - cx
            dy = coords[:, :, 1:2] - cy
            rr = torch.sqrt(dx * dx + dy * dy + 1e-8)
            coords = torch.cat([dx, dy, rr], dim=-1)

        token_pe = self.mlp(coords)
        cls_pe = self.cls_radial_embed.expand(batch_size, -1, -1)
        return torch.cat([cls_pe, token_pe], dim=1)


class MesoContextEncoder(nn.Module):
    def __init__(self, in_chans: int = 4, embed_dim: int = 128) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class DinoV2ChmStem(nn.Module):
    """
    Lightweight Conv/MLP stem encoding the 1 m LiDAR CHM channel into the 4x4 token grid
    to fuse with DINOv2 ViT-Small RGB representations.
    """

    def __init__(self, img_size: int = 32, target_grid: int = 4, embed_dim: int = 128) -> None:
        super().__init__()
        stride = max(1, img_size // target_grid)
        self.target_grid = target_grid
        self.conv = nn.Sequential(
            nn.Conv2d(1, embed_dim // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=stride, stride=stride),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        self.cls_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )

    def forward(self, chm: torch.Tensor) -> torch.Tensor:
        feat = self.conv(chm)
        if feat.shape[-2] != self.target_grid or feat.shape[-1] != self.target_grid:
            feat = F.adaptive_avg_pool2d(feat, (self.target_grid, self.target_grid))
        tokens = feat.flatten(2).transpose(1, 2)
        cls_tok = self.cls_proj(tokens.mean(dim=1, keepdim=True))
        return torch.cat([cls_tok, tokens], dim=1)


class MultiScaleForestFusion(nn.Module):
    """
    Hierarchical multimodal ViT fusing 20 cm RGB + 1 m CHM crown patches with
    50 m Sentinel-1/2 meso context, supporting Dynamic Crown Masking (DCM),
    Crown Positional Encoding (CPE), DINOv2 ViT-Small backbone, and modality ablations.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        vit_depth: int = 4,
        num_species: int = 10,
        dropout: float = 0.1,
        micro_in_chans: int = 4,
        meso_in_chans: int = 6,
        img_size: int = 32,
        patch_size: int = 4,
        meso_size_px: int = 5,
        modality_mode: str = "fusion",
        use_dcm: bool = False,
        use_cpe: bool = False,
        micro_backbone: str = "custom_vit",
        dinov2_pretrained: bool = True,
    ) -> None:
        super().__init__()
        if modality_mode not in VALID_MODALITY_MODES:
            raise ValueError(
                f"Invalid modality_mode='{modality_mode}'. Must be one of {VALID_MODALITY_MODES}."
            )
        if micro_backbone not in VALID_MICRO_BACKBONES:
            raise ValueError(
                f"Invalid micro_backbone='{micro_backbone}'. Must be one of {VALID_MICRO_BACKBONES}."
            )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.micro_in_chans = micro_in_chans
        self.meso_in_chans = meso_in_chans
        self.img_size = img_size
        self.patch_size = patch_size
        self.modality_mode = modality_mode
        self.use_dcm = bool(use_dcm)
        self.use_cpe = bool(use_cpe)
        self.micro_backbone = micro_backbone
        self.uses_lidar_chm = modality_mode in ("fusion", "micro_rgb_chm", "chm_only")

        if modality_mode in ("rgb_only", "rgb_meso"):
            eff_micro_chans = min(3, micro_in_chans)
        elif modality_mode == "chm_only":
            eff_micro_chans = 1
        else:
            eff_micro_chans = micro_in_chans

        self.dinov2_encoder: Optional[nn.Module] = None
        self.dinov2_proj: Optional[nn.Module] = None
        self.chm_stem: Optional[DinoV2ChmStem] = None

        if micro_backbone == "dinov2_vits14":
            self.token_grid_size = 4
            self.dinov2_img_size = 56
            if timm is None:
                raise ImportError("timm is required when micro_backbone='dinov2_vits14'.")
            try:
                self.dinov2_encoder = timm.create_model(
                    "vit_small_patch14_dinov2.lvd142m",
                    pretrained=dinov2_pretrained,
                    img_size=self.dinov2_img_size,
                    num_classes=0,
                )
            except Exception:
                self.dinov2_encoder = timm.create_model(
                    "vit_small_patch14_dinov2.lvd142m",
                    pretrained=False,
                    img_size=self.dinov2_img_size,
                    num_classes=0,
                )
            dino_dim = int(getattr(self.dinov2_encoder, "num_features", 384))
            self.dinov2_proj = nn.Sequential(
                nn.LayerNorm(dino_dim),
                nn.Linear(dino_dim, embed_dim),
            )
            if self.uses_lidar_chm:
                self.chm_stem = DinoV2ChmStem(
                    img_size=img_size,
                    target_grid=self.token_grid_size,
                    embed_dim=embed_dim,
                )
        else:
            self.token_grid_size = img_size // patch_size

        self.patch_embed = PatchEmbedding4Ch(
            img_size=img_size, patch_size=patch_size, in_chans=eff_micro_chans, embed_dim=embed_dim
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.micro_pos_embed = nn.Parameter(
            torch.randn(1, self.patch_embed.num_patches + 1, embed_dim) * 0.02
        )
        self.cpe_encoder: Optional[CrownPositionalEncoding] = (
            CrownPositionalEncoding(grid_size=self.token_grid_size, embed_dim=embed_dim)
            if self.use_cpe
            else None
        )
        self.micro_drop = nn.Dropout(dropout)

        micro_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.micro_transformer = nn.TransformerEncoder(micro_layer, num_layers=vit_depth)

        self.meso_encoder = MesoContextEncoder(in_chans=meso_in_chans, embed_dim=embed_dim)
        self.meso_pos_embed = nn.Parameter(
            torch.randn(1, meso_size_px * meso_size_px, embed_dim) * 0.02
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.fusion_norm = nn.LayerNorm(embed_dim)

        self.stress_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        self.zscore_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        self.species_head = nn.Linear(embed_dim, num_species)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def _slice_micro_channels(self, micro: torch.Tensor) -> torch.Tensor:
        if self.modality_mode in ("rgb_only", "rgb_meso"):
            return micro[:, : min(3, micro.shape[1]), :, :]
        if self.modality_mode == "chm_only":
            if micro.shape[1] >= 4:
                return micro[:, 3:4, :, :]
            return micro[:, -1:, :, :]
        return micro

    def _prepare_token_crown_mask(
        self,
        crown_mask: Optional[torch.Tensor],
        batch_size: int,
        target_grid: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """
        Align boolean token mask (True = inside target crown) to (B, target_grid * target_grid),
        guaranteeing at least 1 valid crown token per sample.
        """
        if crown_mask is None:
            return None

        n_target = target_grid * target_grid
        mask_b = crown_mask.to(device=device)
        if mask_b.dim() == 3:
            mask_f = mask_b.float().unsqueeze(1)
            if mask_b.shape[-1] != target_grid or mask_b.shape[-2] != target_grid:
                mask_f = F.adaptive_avg_pool2d(mask_f, (target_grid, target_grid))
            flat = (mask_f.squeeze(1).reshape(batch_size, n_target)) >= 0.15
        else:
            flat_in = mask_b.reshape(batch_size, -1)
            if flat_in.shape[1] == n_target:
                flat = flat_in.bool()
            else:
                side = int(round(flat_in.shape[1] ** 0.5))
                mask_f = flat_in.float().reshape(batch_size, 1, side, side)
                mask_f = F.adaptive_avg_pool2d(mask_f, (target_grid, target_grid))
                flat = (mask_f.reshape(batch_size, n_target)) >= 0.15

        empty_rows = ~flat.any(dim=1)
        if bool(empty_rows.any()):
            center_idx = (target_grid // 2) * target_grid + (target_grid // 2)
            flat = flat.clone()
            flat[empty_rows, center_idx] = True
        return flat

    def _encode_micro_tokens(
        self,
        micro: torch.Tensor,
        crown_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size = micro.shape[0]
        aligned_mask = self._prepare_token_crown_mask(
            crown_mask=crown_mask,
            batch_size=batch_size,
            target_grid=self.token_grid_size,
            device=micro.device,
        )

        if (
            self.micro_backbone == "dinov2_vits14"
            and self.dinov2_encoder is not None
            and self.dinov2_proj is not None
        ):
            if self.modality_mode == "chm_only" and self.chm_stem is not None:
                chm_slice = micro[:, 3:4, :, :] if micro.shape[1] >= 4 else micro[:, -1:, :, :]
                x_tokens = self.chm_stem(chm_slice)
            else:
                rgb_slice = micro[:, :3, :, :]
                rgb_up = F.interpolate(
                    rgb_slice,
                    size=(self.dinov2_img_size, self.dinov2_img_size),
                    mode="bilinear",
                    align_corners=False,
                )
                dino_feats = self.dinov2_encoder.forward_features(rgb_up)
                n_expected = 1 + self.token_grid_size * self.token_grid_size
                if dino_feats.shape[1] > n_expected:
                    cls_f = dino_feats[:, :1, :]
                    spatial_f = dino_feats[:, -self.token_grid_size * self.token_grid_size :, :]
                    dino_feats = torch.cat([cls_f, spatial_f], dim=1)
                x_tokens = self.dinov2_proj(dino_feats)
                if self.uses_lidar_chm and self.chm_stem is not None and micro.shape[1] >= 4:
                    chm_tokens = self.chm_stem(micro[:, 3:4, :, :])
                    x_tokens = x_tokens + chm_tokens

            if self.use_cpe and self.cpe_encoder is not None:
                x_tokens = x_tokens + self.cpe_encoder(batch_size, aligned_mask)

            if self.use_dcm and aligned_mask is not None:
                keep = torch.cat(
                    [
                        torch.ones((batch_size, 1), dtype=torch.bool, device=micro.device),
                        aligned_mask,
                    ],
                    dim=1,
                )
                x_tokens = x_tokens * keep.unsqueeze(-1).to(x_tokens.dtype)
            return x_tokens, aligned_mask

        micro_sub = self._slice_micro_channels(micro)
        x_micro = self.patch_embed(micro_sub)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x_micro = torch.cat((cls_tokens, x_micro), dim=1)
        pos_embed = self.micro_pos_embed
        if self.use_cpe and self.cpe_encoder is not None:
            pos_embed = pos_embed + self.cpe_encoder(batch_size, aligned_mask)
        x_micro = self.micro_drop(x_micro + pos_embed)

        src_key_padding_mask: Optional[torch.Tensor] = None
        if self.use_dcm and aligned_mask is not None:
            cls_pad = torch.zeros((batch_size, 1), dtype=torch.bool, device=micro.device)
            src_key_padding_mask = torch.cat([cls_pad, ~aligned_mask], dim=1)

        micro_feats = self.micro_transformer(
            x_micro,
            src_key_padding_mask=src_key_padding_mask,
        )
        if self.use_dcm and aligned_mask is not None:
            keep = torch.cat(
                [
                    torch.ones((batch_size, 1), dtype=torch.bool, device=micro.device),
                    aligned_mask,
                ],
                dim=1,
            )
            micro_feats = micro_feats * keep.unsqueeze(-1).to(micro_feats.dtype)

        return micro_feats, aligned_mask

    def forward(
        self,
        micro: torch.Tensor,
        meso: torch.Tensor,
        return_attention: bool = False,
        crown_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        batch_size = micro.shape[0]
        attn_weights = None

        if self.modality_mode == "meso_only":
            meso_feats = self.meso_encoder(meso) + self.meso_pos_embed
            cls_tokens = self.cls_token.expand(batch_size, -1, -1) + self.micro_pos_embed[:, :1, :]
            fused_feats, attn_weights = self.cross_attn(
                query=cls_tokens,
                key=meso_feats,
                value=meso_feats,
                need_weights=return_attention,
                average_attn_weights=not return_attention,
            )
            fused_feats = self.fusion_norm(cls_tokens + fused_feats)
            tree_repr = fused_feats[:, 0]
        else:
            micro_feats, aligned_mask = self._encode_micro_tokens(micro, crown_mask=crown_mask)

            if self.modality_mode in ("rgb_only", "chm_only", "micro_rgb_chm"):
                normed = self.fusion_norm(micro_feats)
                if self.use_dcm and aligned_mask is not None:
                    mask_f = aligned_mask.unsqueeze(-1).to(normed.dtype)
                    denom = mask_f.sum(dim=1).clamp(min=1.0)
                    masked_pool = (normed[:, 1:, :] * mask_f).sum(dim=1) / denom
                    tree_repr = 0.5 * (normed[:, 0] + masked_pool)
                else:
                    tree_repr = normed[:, 0]
                if return_attention:
                    n_meso_tokens = meso.shape[-2] * meso.shape[-1]
                    attn_weights = torch.zeros(
                        (batch_size, self.num_heads, 1, n_meso_tokens),
                        device=micro.device,
                        dtype=micro.dtype,
                    )
            else:
                meso_feats = self.meso_encoder(meso) + self.meso_pos_embed
                fused_feats, attn_weights = self.cross_attn(
                    query=micro_feats,
                    key=meso_feats,
                    value=meso_feats,
                    need_weights=return_attention,
                    average_attn_weights=not return_attention,
                )
                fused_feats = self.fusion_norm(micro_feats + fused_feats)
                if self.use_dcm and aligned_mask is not None:
                    mask_f = aligned_mask.unsqueeze(-1).to(fused_feats.dtype)
                    denom = mask_f.sum(dim=1).clamp(min=1.0)
                    masked_pool = (fused_feats[:, 1:, :] * mask_f).sum(dim=1) / denom
                    tree_repr = 0.5 * (fused_feats[:, 0] + masked_pool)
                else:
                    tree_repr = fused_feats[:, 0]

        stress_logits = self.stress_head(tree_repr).squeeze(-1)
        zscore_pred = self.zscore_head(tree_repr).squeeze(-1)
        species_logits = self.species_head(tree_repr)

        outputs: Dict[str, Any] = {
            "stress_logits": stress_logits,
            "zscore_pred": zscore_pred,
            "species_logits": species_logits,
            "features": tree_repr,
        }

        if return_attention and attn_weights is not None:
            outputs["cls_cross_attn"] = attn_weights[:, :, 0, :]

        return outputs
