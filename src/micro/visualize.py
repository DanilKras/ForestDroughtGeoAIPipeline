from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch


def _denormalize_tensor(
    tensor: torch.Tensor,
    mean_seq: Optional[list[float]],
    std_seq: Optional[list[float]],
) -> torch.Tensor:
    out = tensor.detach().cpu().float()
    if mean_seq is not None and std_seq is not None and len(mean_seq) == out.shape[0]:
        mean_t = torch.tensor(mean_seq, dtype=torch.float32).view(-1, 1, 1)
        std_t = torch.tensor(std_seq, dtype=torch.float32).view(-1, 1, 1)
        out = out * std_t + mean_t
    return out


def plot_tree_attention_audit(
    micro_tensor: torch.Tensor,
    meso_tensor: torch.Tensor,
    attn_weights: torch.Tensor,
    pred_prob: float,
    true_label: int,
    save_path: Optional[Path] = None,
    channel_stats: Optional[Dict[str, Any]] = None,
) -> None:
    mean_attn = attn_weights.detach().mean(dim=0).cpu().numpy().reshape(5, 5)

    micro_denorm = _denormalize_tensor(
        micro_tensor,
        channel_stats.get("micro_mean") if channel_stats else None,
        channel_stats.get("micro_std") if channel_stats else None,
    )
    meso_denorm = _denormalize_tensor(
        meso_tensor,
        channel_stats.get("meso_mean") if channel_stats else None,
        channel_stats.get("meso_std") if channel_stats else None,
    )

    rgb = np.clip(micro_denorm[:3].permute(1, 2, 0).numpy(), 0.0, 1.0)
    chm = np.clip(micro_denorm[3].numpy(), 0.0, 1.0) * 50.0
    ndvi = np.clip(meso_denorm[2].numpy(), 0.0, 1.0) * 2.0 - 1.0
    ndmi = np.clip(meso_denorm[3].numpy(), 0.0, 1.0) * 2.0 - 1.0

    fig, axes = plt.subplots(1, 5, figsize=(18, 4), dpi=200)

    axes[0].imshow(rgb)
    axes[0].set_title(
        f"Crown RGB (20 cm)\nTrue: {'Stressed' if true_label == 1 else 'Healthy'}",
        fontsize=10,
    )
    axes[0].axis("off")

    im1 = axes[1].imshow(chm, cmap="viridis")
    axes[1].set_title("Canopy Height (m)", fontsize=10)
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(ndvi, cmap="YlGn", vmin=0.0, vmax=0.9)
    axes[2].set_title("Meso NDVI (10 m)", fontsize=10)
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    im3 = axes[3].imshow(ndmi, cmap="Blues", vmin=-0.2, vmax=0.6)
    axes[3].set_title("Meso NDMI (10 m)", fontsize=10)
    axes[3].axis("off")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    im4 = axes[4].imshow(mean_attn, cmap="hot")
    axes[4].set_title(
        f"Cross-Attention Focus\nPred Stress: {pred_prob:.2%}",
        fontsize=10,
        fontweight="bold",
    )
    axes[4].axis("off")
    plt.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.04)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
