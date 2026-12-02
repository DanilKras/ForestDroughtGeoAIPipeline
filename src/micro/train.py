import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader

from src.micro.model import VALID_MICRO_BACKBONES, VALID_MODALITY_MODES, MultiScaleForestFusion
from src.micro.tree_dataset import VALID_TARGET_MODES, MultiScaleTreeDataset
from utils.config_loader import load_config
from utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

config = load_config()
m_cfg = config["micro"]
m_paths = m_cfg["paths"]
s_cfg = m_cfg["sentinel"]
t_cfg = m_cfg["training"]

MICRO_CRS = m_cfg.get("crs", "EPSG:23700")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = int(t_cfg.get("batch_size", 64))
EPOCHS = int(t_cfg.get("epochs", 15))
LR = float(t_cfg.get("learning_rate", 3e-4))
DINOV2_BACKBONE_LR = float(t_cfg.get("dinov2_backbone_lr", 1e-5))
WEIGHT_DECAY = float(t_cfg.get("weight_decay", 1e-4))

MICRO_IN_CHANS = int(t_cfg.get("micro_in_chans", 4))
MESO_IN_CHANS = int(t_cfg.get("meso_in_chans", 6))
MICRO_SIZE_PX = int(t_cfg.get("micro_size_px", 32))
MESO_SIZE_PX = int(t_cfg.get("meso_size_px", 5))
MESO_WINDOW_M = float(t_cfg.get("meso_window_m", 50.0))
EMBED_DIM = int(t_cfg.get("embed_dim", 128))
NUM_HEADS = int(t_cfg.get("num_heads", 4))
VIT_DEPTH = int(t_cfg.get("vit_depth", 4))
PATCH_SIZE = int(t_cfg.get("patch_size", 4))
DEFAULT_MODALITY_MODE = str(t_cfg.get("modality_mode", "fusion"))
DEFAULT_TARGET_MODE = str(t_cfg.get("target_mode", "allometry_zscore"))
DEFAULT_MICRO_BACKBONE = str(t_cfg.get("micro_backbone", "custom_vit"))
DEFAULT_USE_DCM = bool(t_cfg.get("use_dcm", False))
DEFAULT_USE_CPE = bool(t_cfg.get("use_cpe", False))
S2_L2A_OFFSET = float(s_cfg.get("s2_l2a_baseline_04_offset", 1000.0))

CROWNS_PATH = PROJECT_ROOT / m_paths["annotated_crowns_gpkg"]
ORTHO_PATH = PROJECT_ROOT / m_paths["ortho_tif"]
CHM_PATH = PROJECT_ROOT / m_paths["chm_tif"]
SENTINEL_PATH = PROJECT_ROOT / s_cfg["output_composite"]
SPECIES_MAPPING_PATH = PROJECT_ROOT / m_paths.get(
    "species_mapping_json", "data/02_processed/micro_species_mapping.json"
)
NORM_STATS_PATH = PROJECT_ROOT / m_paths.get(
    "norm_stats_json", "data/02_processed/micro_norm_stats.json"
)
ABLATIONS_JSON_PATH = PROJECT_ROOT / m_paths.get(
    "modality_ablations_json", "data/03_results/micro_modality_ablations.json"
)
MODALITY_BACKBONE_ABLATION_JSON_PATH = PROJECT_ROOT / m_paths.get(
    "modality_backbone_ablation_json", "data/03_results/micro_modality_backbone_ablation.json"
)


def find_optimal_f1_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> Tuple[float, float]:
    """
    Select classification probability threshold maximizing F1 score on a validation set.
    """
    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5, 0.0

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
    best_f1 = float(f1_scores[best_idx])
    return best_threshold, best_f1


def get_dataloaders(
    target_mode: str = DEFAULT_TARGET_MODE,
    include_test: bool = False,
) -> Tuple[
    DataLoader, DataLoader, int, Dict[str, Any], Dict[str, list], float, Optional[DataLoader]
]:
    """
    Instantiate PyTorch DataLoaders for spatially partitioned training and validation subsets,
    using fixed train-only species mapping and train-only channel normalization statistics.
    """
    species_source = SPECIES_MAPPING_PATH if SPECIES_MAPPING_PATH.exists() else None
    train_ds = MultiScaleTreeDataset(
        crowns_path=CROWNS_PATH,
        ortho_path=ORTHO_PATH,
        chm_path=CHM_PATH,
        sentinel_path=SENTINEL_PATH,
        split="train",
        micro_size_px=MICRO_SIZE_PX,
        patch_size=PATCH_SIZE,
        meso_window_m=MESO_WINDOW_M,
        meso_size_px=MESO_SIZE_PX,
        meso_in_chans=MESO_IN_CHANS,
        s2_l2a_offset=S2_L2A_OFFSET,
        expected_crs=MICRO_CRS,
        species_to_idx=species_source,
        target_mode=target_mode,
    )

    if not SPECIES_MAPPING_PATH.exists() and train_ds.species_to_idx:
        SPECIES_MAPPING_PATH.parent.mkdir(parents=True, exist_ok=True)
        SPECIES_MAPPING_PATH.write_text(
            json.dumps({str(k): int(v) for k, v in train_ds.species_to_idx.items()}, indent=2),
            encoding="utf-8",
        )

    channel_stats = MultiScaleTreeDataset.compute_train_channel_stats(train_ds, max_samples=5000)
    train_ds.set_channel_stats(channel_stats)

    norm_payload: Dict[str, Any] = {}
    if NORM_STATS_PATH.exists():
        try:
            norm_payload = json.loads(NORM_STATS_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(f"Failed to parse existing {NORM_STATS_PATH}; resetting stats: {exc}")
            norm_payload = {}
    norm_payload["channels"] = channel_stats
    NORM_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    NORM_STATS_PATH.write_text(json.dumps(norm_payload, indent=2), encoding="utf-8")

    val_ds = MultiScaleTreeDataset(
        crowns_path=CROWNS_PATH,
        ortho_path=ORTHO_PATH,
        chm_path=CHM_PATH,
        sentinel_path=SENTINEL_PATH,
        split="val",
        micro_size_px=MICRO_SIZE_PX,
        patch_size=PATCH_SIZE,
        meso_window_m=MESO_WINDOW_M,
        meso_size_px=MESO_SIZE_PX,
        meso_in_chans=MESO_IN_CHANS,
        s2_l2a_offset=S2_L2A_OFFSET,
        expected_crs=MICRO_CRS,
        species_to_idx=train_ds.species_to_idx,
        channel_stats=channel_stats,
        target_mode=target_mode,
    )

    labels = train_ds.gdf[train_ds.target_col].to_numpy(dtype=np.float64)
    n_pos = float(np.sum(labels == 1.0))
    n_neg = float(np.sum(labels == 0.0))
    pos_weight_val = float(n_neg / max(n_pos, 1.0)) if n_pos > 0 else 1.0

    num_workers = 0 if os.name == "nt" else 4
    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=pin_mem
    )

    test_loader: Optional[DataLoader] = None
    if include_test:
        test_ds = MultiScaleTreeDataset(
            crowns_path=CROWNS_PATH,
            ortho_path=ORTHO_PATH,
            chm_path=CHM_PATH,
            sentinel_path=SENTINEL_PATH,
            split="test",
            micro_size_px=MICRO_SIZE_PX,
            patch_size=PATCH_SIZE,
            meso_window_m=MESO_WINDOW_M,
            meso_size_px=MESO_SIZE_PX,
            meso_in_chans=MESO_IN_CHANS,
            s2_l2a_offset=S2_L2A_OFFSET,
            expected_crs=MICRO_CRS,
            species_to_idx=train_ds.species_to_idx,
            channel_stats=channel_stats,
            target_mode=target_mode,
        )
        if len(test_ds) > 0:
            test_loader = DataLoader(
                test_ds,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_mem,
            )

    num_species = len(train_ds.species_to_idx) or 15
    return (
        train_loader,
        val_loader,
        num_species,
        dict(train_ds.species_to_idx),
        channel_stats,
        pos_weight_val,
        test_loader,
    )


def _build_optimizer(model: MultiScaleForestFusion) -> torch.optim.Optimizer:
    """
    Build AdamW optimizer with differential learning rate (1e-5) for the pretrained
    DINOv2 ViT-Small RGB encoder when micro_backbone == 'dinov2_vits14'.
    """
    if model.micro_backbone == "dinov2_vits14" and model.dinov2_encoder is not None:
        dino_ids = {id(p) for p in model.dinov2_encoder.parameters()}
        dino_params = [p for p in model.dinov2_encoder.parameters() if p.requires_grad]
        other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in dino_ids]
        return torch.optim.AdamW(
            [
                {"params": dino_params, "lr": DINOV2_BACKBONE_LR},
                {"params": other_params, "lr": LR},
            ],
            weight_decay=WEIGHT_DECAY,
        )
    return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion_stress: nn.Module,
    criterion_reg: nn.Module,
    criterion_sp: nn.Module,
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    """
    Execute one training epoch with mixed-precision arithmetic and composite loss functions.
    """
    model.train()
    total_loss, stress_loss_acc = 0.0, 0.0
    n_steps = 0

    for step, batch in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        micro = batch["micro"].to(DEVICE, non_blocking=True)
        meso = batch["meso"].to(DEVICE, non_blocking=True)
        crown_mask = batch.get("crown_mask")
        if crown_mask is not None:
            crown_mask = crown_mask.to(DEVICE, non_blocking=True)
        labels = batch["label"].to(DEVICE, non_blocking=True)
        zscores = batch["zscore"].to(DEVICE, non_blocking=True)
        species = batch["species_idx"].to(DEVICE, non_blocking=True)

        optimizer.zero_grad()

        use_amp = torch.cuda.is_available()
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(micro, meso, crown_mask=crown_mask)
            l_stress = criterion_stress(out["stress_logits"], labels)
            l_zscore = criterion_reg(out["zscore_pred"], zscores)
            l_species = criterion_sp(out["species_logits"], species)
            loss = l_stress + 0.5 * l_zscore + 0.3 * l_species

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item())
        stress_loss_acc += float(l_stress.item())
        n_steps += 1

    denom = max(n_steps, 1)
    return total_loss / denom, stress_loss_acc / denom


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion_stress: nn.Module,
    max_batches: Optional[int] = None,
) -> Tuple[float, float, float, float, float, np.ndarray, np.ndarray]:
    """
    Evaluate validation performance across independent spatial blocks and tune
    F1 decision threshold strictly on validation probabilities.
    """
    model.eval()
    val_loss = 0.0
    all_preds, all_labels = [], []
    use_amp = torch.cuda.is_available()
    n_steps = 0

    for step, batch in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        micro = batch["micro"].to(DEVICE, non_blocking=True)
        meso = batch["meso"].to(DEVICE, non_blocking=True)
        crown_mask = batch.get("crown_mask")
        if crown_mask is not None:
            crown_mask = crown_mask.to(DEVICE, non_blocking=True)
        labels = batch["label"].to(DEVICE, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(micro, meso, crown_mask=crown_mask)
            loss = criterion_stress(out["stress_logits"], labels)
            probs = torch.sigmoid(out["stress_logits"])

        val_loss += float(loss.item())
        all_preds.extend(probs.float().cpu().numpy())
        all_labels.extend(labels.float().cpu().numpy())
        n_steps += 1

    all_preds_arr = np.array(all_preds, dtype=np.float64)
    all_labels_arr = np.array(all_labels, dtype=np.float64)

    has_two_classes = len(np.unique(all_labels_arr)) >= 2
    roc_auc = (
        float(roc_auc_score(all_labels_arr, all_preds_arr)) if has_two_classes else float("nan")
    )
    pr_auc = (
        float(average_precision_score(all_labels_arr, all_preds_arr))
        if has_two_classes
        else float("nan")
    )
    val_best_thr, val_best_f1 = find_optimal_f1_threshold(all_labels_arr, all_preds_arr)

    return (
        val_loss / max(n_steps, 1),
        roc_auc,
        pr_auc,
        val_best_thr,
        val_best_f1,
        all_labels_arr,
        all_preds_arr,
    )


def extract_obia_zonal_features_from_loader(
    loader: DataLoader,
    max_batches: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract tabular OBIA Crown-Zonal descriptors per tree crown:
    - CHM zonal statistics (mean, std, p80, p99) inside the rasterized crown polygon
    - Leaf-off RGB spectral/texture stats (per-channel mean, std, Sobel gradient magnitude mean/std)
    - Sentinel-1/2 meso context summary (per-band mean and std across the 50 m window)
    - Species index encoding
    """
    feats_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []

    for step, batch in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        micro = batch["micro"].detach().cpu().numpy().astype(np.float64)
        meso = batch["meso"].detach().cpu().numpy().astype(np.float64)
        species = batch["species_idx"].detach().cpu().numpy().astype(np.float64)
        labels = batch["label"].detach().cpu().numpy().astype(np.float64)
        crown_mask = batch.get("crown_mask")

        bsz, _, h_px, w_px = micro.shape
        if crown_mask is not None:
            cm_np = crown_mask.detach().cpu().numpy().reshape(bsz, -1)
            grid_s = int(round(cm_np.shape[1] ** 0.5))
            cm_2d = cm_np.reshape(bsz, grid_s, grid_s)
            rep_y = max(1, h_px // grid_s)
            rep_x = max(1, w_px // grid_s)
            px_masks = np.repeat(np.repeat(cm_2d, rep_y, axis=1), rep_x, axis=2)[
                :, :h_px, :w_px
            ].astype(bool)
        else:
            px_masks = np.ones((bsz, h_px, w_px), dtype=bool)

        batch_rows = np.zeros((bsz, 31), dtype=np.float32)
        for i in range(bsz):
            m_mask = px_masks[i]
            if not np.any(m_mask):
                m_mask = np.ones((h_px, w_px), dtype=bool)

            chm_px = micro[i, 3][m_mask] if micro.shape[1] >= 4 else micro[i, -1][m_mask]
            chm_mean = float(np.mean(chm_px))
            chm_std = float(np.std(chm_px))
            chm_p80 = float(np.percentile(chm_px, 80))
            chm_p99 = float(np.percentile(chm_px, 99))

            rgb_stats: List[float] = []
            n_rgb = min(3, micro.shape[1])
            for c_idx in range(n_rgb):
                c_img = micro[i, c_idx]
                c_masked = c_img[m_mask]
                gx = np.diff(c_img, axis=1, prepend=c_img[:, :1])
                gy = np.diff(c_img, axis=0, prepend=c_img[:1, :])
                grad = np.hypot(gx, gy)[m_mask]
                rgb_stats.extend(
                    [
                        float(np.mean(c_masked)),
                        float(np.std(c_masked)),
                        float(np.mean(grad)),
                        float(np.std(grad)),
                    ]
                )
            while len(rgb_stats) < 12:
                rgb_stats.append(0.0)

            meso_means = np.mean(meso[i], axis=(-2, -1)).tolist()
            meso_stds = np.std(meso[i], axis=(-2, -1)).tolist()
            while len(meso_means) < 6:
                meso_means.append(0.0)
                meso_stds.append(0.0)

            crown_area_frac = float(np.mean(m_mask))
            row_vec = [
                chm_mean,
                chm_std,
                chm_p80,
                chm_p99,
                *rgb_stats[:12],
                *meso_means[:6],
                *meso_stds[:6],
                crown_area_frac,
                float(species[i]),
                float(chm_p99 - chm_mean),
            ]
            batch_rows[i] = np.asarray(row_vec, dtype=np.float32)

        feats_list.append(batch_rows)
        labels_list.append(labels)

    if not feats_list:
        return np.zeros((0, 31), dtype=np.float32), np.zeros((0,), dtype=np.float64)
    return np.concatenate(feats_list, axis=0), np.concatenate(labels_list, axis=0)


def evaluate_obia_crown_zonal_xgboost(
    dataloaders_bundle: Tuple,
    target_mode: str = DEFAULT_TARGET_MODE,
    max_train_batches: Optional[int] = None,
    max_eval_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Train and evaluate an Object-Based Image Analysis (OBIA) Crown-Zonal XGBoost baseline
    on the exact same stand-grouped spatial train/val/test splits as MultiScaleForestFusion.
    """
    train_loader, val_loader, _, _, _, pos_weight_val, test_loader = dataloaders_bundle
    X_train, y_train = extract_obia_zonal_features_from_loader(
        train_loader, max_batches=max_train_batches
    )
    X_val, y_val = extract_obia_zonal_features_from_loader(val_loader, max_batches=max_eval_batches)

    if len(X_train) == 0 or len(np.unique(y_train)) < 2:
        return {
            "architecture": "OBIA_Crown_Zonal_XGBoost",
            "target_mode": target_mode,
            "uses_lidar_chm": True,
            "tautology_free_wrt_chm": bool(target_mode == "spectral_delta_ndmi"),
            "n_features": 31,
            "val_roc_auc": None,
            "val_pr_auc": None,
            "val_best_threshold": 0.5,
            "val_best_f1": None,
            "test_roc_auc": None,
            "test_pr_auc": None,
            "test_f1_at_val_thr": None,
        }

    clf = xgb.XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=float(pos_weight_val),
        random_state=42,
        eval_metric="aucpr",
        n_jobs=2,
    )
    clf.fit(X_train, y_train.astype(int))

    val_probs = clf.predict_proba(X_val)[:, 1] if len(X_val) > 0 else np.array([])
    has_two_val = len(np.unique(y_val)) >= 2
    val_roc = float(roc_auc_score(y_val, val_probs)) if has_two_val else float("nan")
    val_pr = float(average_precision_score(y_val, val_probs)) if has_two_val else float("nan")
    val_thr, val_f1 = find_optimal_f1_threshold(y_val, val_probs)

    summary: Dict[str, Any] = {
        "architecture": "OBIA_Crown_Zonal_XGBoost",
        "target_mode": target_mode,
        "uses_lidar_chm": True,
        "tautology_free_wrt_chm": bool(target_mode == "spectral_delta_ndmi"),
        "n_features": int(X_train.shape[1]),
        "val_roc_auc": round(val_roc, 6) if np.isfinite(val_roc) else None,
        "val_pr_auc": round(val_pr, 6) if np.isfinite(val_pr) else None,
        "val_best_threshold": round(float(val_thr), 6),
        "val_best_f1": round(float(val_f1), 6),
        "test_roc_auc": None,
        "test_pr_auc": None,
        "test_f1_at_val_thr": None,
    }

    if test_loader is not None:
        X_test, y_test = extract_obia_zonal_features_from_loader(
            test_loader, max_batches=max_eval_batches
        )
        if len(X_test) > 0 and len(np.unique(y_test)) >= 2:
            test_probs = clf.predict_proba(X_test)[:, 1]
            t_roc = float(roc_auc_score(y_test, test_probs))
            t_pr = float(average_precision_score(y_test, test_probs))
            t_f1 = float(f1_score(y_test, (test_probs >= val_thr).astype(int), zero_division=0))
            summary["test_roc_auc"] = round(t_roc, 6) if np.isfinite(t_roc) else None
            summary["test_pr_auc"] = round(t_pr, 6) if np.isfinite(t_pr) else None
            summary["test_f1_at_val_thr"] = round(t_f1, 6) if np.isfinite(t_f1) else None

    logger.info(
        f"[OBIA Crown-Zonal XGBoost | {target_mode}] Val ROC-AUC: {summary['val_roc_auc']} | "
        f"Val PR-AUC: {summary['val_pr_auc']} | Test ROC-AUC: {summary['test_roc_auc']}"
    )
    return summary


def train_single_experiment(
    modality_mode: str = DEFAULT_MODALITY_MODE,
    target_mode: str = DEFAULT_TARGET_MODE,
    epochs: int = EPOCHS,
    checkpoint_path: Optional[Path] = None,
    max_train_batches: Optional[int] = None,
    max_eval_batches: Optional[int] = None,
    dataloaders_bundle: Optional[Tuple] = None,
    use_dcm: bool = DEFAULT_USE_DCM,
    use_cpe: bool = DEFAULT_USE_CPE,
    micro_backbone: str = DEFAULT_MICRO_BACKBONE,
    dinov2_pretrained: bool = True,
) -> Dict[str, Any]:
    """
    Train one MultiScaleForestFusion configuration on train split, tune F1 threshold
    on val split, save best checkpoint, and evaluate held-out test metrics if available.
    """
    if modality_mode not in VALID_MODALITY_MODES:
        raise ValueError(
            f"Unsupported modality_mode='{modality_mode}'. Valid: {VALID_MODALITY_MODES}"
        )
    if target_mode not in VALID_TARGET_MODES:
        raise ValueError(f"Unsupported target_mode='{target_mode}'. Valid: {VALID_TARGET_MODES}")
    if micro_backbone not in VALID_MICRO_BACKBONES:
        raise ValueError(
            f"Unsupported micro_backbone='{micro_backbone}'. Valid: {VALID_MICRO_BACKBONES}"
        )

    torch.manual_seed(42)
    np.random.seed(42)

    if dataloaders_bundle is None:
        dataloaders_bundle = get_dataloaders(target_mode=target_mode, include_test=True)

    (
        train_loader,
        val_loader,
        num_species,
        species_to_idx,
        channel_stats,
        pos_weight_val,
        test_loader,
    ) = dataloaders_bundle

    model = MultiScaleForestFusion(
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        vit_depth=VIT_DEPTH,
        num_species=num_species,
        dropout=0.1,
        micro_in_chans=MICRO_IN_CHANS,
        meso_in_chans=MESO_IN_CHANS,
        img_size=MICRO_SIZE_PX,
        patch_size=PATCH_SIZE,
        meso_size_px=MESO_SIZE_PX,
        modality_mode=modality_mode,
        use_dcm=use_dcm,
        use_cpe=use_cpe,
        micro_backbone=micro_backbone,
        dinov2_pretrained=dinov2_pretrained,
    ).to(DEVICE)

    optimizer = _build_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=DEVICE)
    criterion_stress = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    criterion_reg = nn.SmoothL1Loss()
    criterion_sp = nn.CrossEntropyLoss()

    best_pr_auc = -1.0
    best_summary: Dict[str, Any] = {}
    if checkpoint_path is None:
        if (
            modality_mode == "fusion"
            and target_mode == "allometry_zscore"
            and not use_dcm
            and not use_cpe
            and micro_backbone == "custom_vit"
        ):
            checkpoint_path = MODELS_DIR / "forest_fusion_best.pt"
        else:
            suffix = f"_{micro_backbone}"
            if use_dcm:
                suffix += "_dcm"
            if use_cpe:
                suffix += "_cpe"
            checkpoint_path = (
                MODELS_DIR / f"forest_fusion_{modality_mode}_{target_mode}{suffix}_best.pt"
            )

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_stress_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            criterion_stress,
            criterion_reg,
            criterion_sp,
            max_batches=max_train_batches,
        )
        val_loss, roc_auc, pr_auc, val_thr, val_f1, _, _ = evaluate(
            model, val_loader, criterion_stress, max_batches=max_eval_batches
        )
        scheduler.step()

        elapsed = time.time() - t0
        logger.info(
            f"[{modality_mode} | {micro_backbone} | dcm={use_dcm} cpe={use_cpe} | {target_mode}] "
            f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] | "
            f"Train Loss: {train_loss:.4f} (Stress: {train_stress_loss:.4f}) | "
            f"Val Loss: {val_loss:.4f} | ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | "
            f"Val F1: {val_f1:.4f} @ {val_thr:.3f}"
        )

        score_key = pr_auc if np.isfinite(pr_auc) else -val_loss
        if score_key > best_pr_auc:
            best_pr_auc = score_key
            best_summary = {
                "modality_mode": modality_mode,
                "target_mode": target_mode,
                "micro_backbone": micro_backbone,
                "use_dcm": bool(use_dcm),
                "use_cpe": bool(use_cpe),
                "uses_lidar_chm": bool(model.uses_lidar_chm),
                "tautology_free_wrt_chm": bool(
                    not model.uses_lidar_chm or target_mode == "spectral_delta_ndmi"
                ),
                "best_epoch": int(epoch),
                "val_roc_auc": round(float(roc_auc), 6) if np.isfinite(roc_auc) else None,
                "val_pr_auc": round(float(pr_auc), 6) if np.isfinite(pr_auc) else None,
                "val_best_threshold": round(float(val_thr), 6),
                "val_best_f1": round(float(val_f1), 6),
            }
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "modality_mode": modality_mode,
                    "target_mode": target_mode,
                    "micro_backbone": micro_backbone,
                    "use_dcm": bool(use_dcm),
                    "use_cpe": bool(use_cpe),
                    "best_pr_auc": pr_auc,
                    "roc_auc": roc_auc,
                    "val_best_threshold": val_thr,
                    "val_best_f1": val_f1,
                    "species_to_idx": species_to_idx,
                    "channel_stats": channel_stats,
                },
                checkpoint_path,
            )

    if test_loader is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        val_thr_frozen = float(ckpt.get("val_best_threshold", 0.5))
        _, t_roc, t_pr, _, _, y_t, p_t = evaluate(
            model, test_loader, criterion_stress, max_batches=max_eval_batches
        )
        t_f1 = (
            float(f1_score(y_t, (p_t >= val_thr_frozen).astype(int), zero_division=0))
            if len(y_t) > 0
            else float("nan")
        )
        best_summary["test_roc_auc"] = round(float(t_roc), 6) if np.isfinite(t_roc) else None
        best_summary["test_pr_auc"] = round(float(t_pr), 6) if np.isfinite(t_pr) else None
        best_summary["test_f1_at_val_thr"] = round(float(t_f1), 6) if np.isfinite(t_f1) else None
        best_summary["checkpoint_path"] = str(checkpoint_path)

    return best_summary


def run_modality_ablations(
    modality_modes: Sequence[str] = VALID_MODALITY_MODES,
    target_mode: str = DEFAULT_TARGET_MODE,
    epochs: int = EPOCHS,
    output_json_path: Optional[Path] = None,
    max_train_batches: Optional[int] = None,
) -> Dict[str, Any]:
    bundle = get_dataloaders(target_mode=target_mode, include_test=True)
    results: Dict[str, Any] = {}
    for mode in modality_modes:
        ckpt_out = MODELS_DIR / f"forest_fusion_ablation_{mode}_{target_mode}.pt"
        results[mode] = train_single_experiment(
            modality_mode=mode,
            target_mode=target_mode,
            epochs=epochs,
            checkpoint_path=ckpt_out,
            max_train_batches=max_train_batches,
            dataloaders_bundle=bundle,
        )

    out_path = Path(output_json_path) if output_json_path is not None else ABLATIONS_JSON_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info(f"Saved micro modality ablation report -> {out_path}")
    return results


def run_modality_backbone_ablation_suite(
    target_mode: str = DEFAULT_TARGET_MODE,
    epochs: int = 3,
    output_json_path: Optional[Path] = None,
    max_train_batches: Optional[int] = 40,
    max_eval_batches: Optional[int] = 25,
    dinov2_pretrained: bool = False,
    dataloaders_bundle: Optional[Tuple] = None,
) -> Dict[str, Any]:
    """
    Scientific Experiment & Ablation Suite comparing:
    (1) OBIA Crown-Zonal XGBoost baseline
    (2) MultiScaleForestFusion without DCM/CPE
    (3) MultiScaleForestFusion with DCM + CPE (Crown-BERT 2026 morphology-aware attention)
    (4) dinov2_vits14 backbone (with differential LR 1e-5 + CHM stem)
    (5) Modality ablations (RGB-only, CHM-only, Micro-only without Sentinel Meso Cross-Attention, Full Multi-Scale Fusion)
    on identical stand-grouped spatial blocks.
    """
    bundle = (
        dataloaders_bundle
        if dataloaders_bundle is not None
        else get_dataloaders(target_mode=target_mode, include_test=True)
    )

    obia_baseline = evaluate_obia_crown_zonal_xgboost(
        dataloaders_bundle=bundle,
        target_mode=target_mode,
        max_train_batches=max_train_batches,
        max_eval_batches=max_eval_batches,
    )

    fusion_no_dcm_cpe = train_single_experiment(
        modality_mode="fusion",
        target_mode=target_mode,
        epochs=epochs,
        checkpoint_path=MODELS_DIR / f"suite_fusion_no_dcm_cpe_{target_mode}.pt",
        max_train_batches=max_train_batches,
        max_eval_batches=max_eval_batches,
        dataloaders_bundle=bundle,
        use_dcm=False,
        use_cpe=False,
        micro_backbone="custom_vit",
    )

    fusion_with_dcm_cpe = train_single_experiment(
        modality_mode="fusion",
        target_mode=target_mode,
        epochs=epochs,
        checkpoint_path=MODELS_DIR / f"suite_fusion_with_dcm_cpe_{target_mode}.pt",
        max_train_batches=max_train_batches,
        max_eval_batches=max_eval_batches,
        dataloaders_bundle=bundle,
        use_dcm=True,
        use_cpe=True,
        micro_backbone="custom_vit",
    )

    dinov2_fusion = train_single_experiment(
        modality_mode="fusion",
        target_mode=target_mode,
        epochs=epochs,
        checkpoint_path=MODELS_DIR / f"suite_dinov2_vits14_fusion_{target_mode}.pt",
        max_train_batches=max_train_batches,
        max_eval_batches=max_eval_batches,
        dataloaders_bundle=bundle,
        use_dcm=True,
        use_cpe=True,
        micro_backbone="dinov2_vits14",
        dinov2_pretrained=dinov2_pretrained,
    )

    rgb_only = train_single_experiment(
        modality_mode="rgb_only",
        target_mode=target_mode,
        epochs=epochs,
        checkpoint_path=MODELS_DIR / f"suite_rgb_only_{target_mode}.pt",
        max_train_batches=max_train_batches,
        max_eval_batches=max_eval_batches,
        dataloaders_bundle=bundle,
        use_dcm=True,
        use_cpe=True,
        micro_backbone="custom_vit",
    )

    chm_only = train_single_experiment(
        modality_mode="chm_only",
        target_mode=target_mode,
        epochs=epochs,
        checkpoint_path=MODELS_DIR / f"suite_chm_only_{target_mode}.pt",
        max_train_batches=max_train_batches,
        max_eval_batches=max_eval_batches,
        dataloaders_bundle=bundle,
        use_dcm=True,
        use_cpe=True,
        micro_backbone="custom_vit",
    )

    micro_only_no_meso = train_single_experiment(
        modality_mode="micro_rgb_chm",
        target_mode=target_mode,
        epochs=epochs,
        checkpoint_path=MODELS_DIR / f"suite_micro_rgb_chm_{target_mode}.pt",
        max_train_batches=max_train_batches,
        max_eval_batches=max_eval_batches,
        dataloaders_bundle=bundle,
        use_dcm=True,
        use_cpe=True,
        micro_backbone="custom_vit",
    )

    report: Dict[str, Any] = {
        "experiment_suite": "micro_modality_backbone_ablation",
        "references": [
            "Crown-BERT (2026) GIScience & Remote Sensing 10.1080/15481603.2026.2671600",
            "Geomatics (2026) 6(5):113 10.3390/geomatics6050113",
        ],
        "target_mode": target_mode,
        "spatial_protocol": "Stand-grouped 1.2 km spatial blocks with >= 60 m guard buffer",
        "epochs": int(epochs),
        "max_train_batches": max_train_batches,
        "max_eval_batches": max_eval_batches,
        "benchmarks": {
            "1_obia_zonal_xgboost": obia_baseline,
            "2_multiscale_fusion_without_dcm_cpe": fusion_no_dcm_cpe,
            "3_multiscale_fusion_with_dcm_cpe": fusion_with_dcm_cpe,
            "4_dinov2_vits14_backbone": dinov2_fusion,
            "5_modality_ablations": {
                "rgb_only": rgb_only,
                "chm_only": chm_only,
                "micro_only_without_sentinel_meso": micro_only_no_meso,
                "full_multiscale_fusion": fusion_with_dcm_cpe,
            },
        },
    }

    out_path = (
        Path(output_json_path)
        if output_json_path is not None
        else MODALITY_BACKBONE_ABLATION_JSON_PATH
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"Saved micro modality & backbone ablation report -> {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train MultiScaleForestFusion or run scientific modality/backbone ablations."
    )
    parser.add_argument(
        "--modality",
        type=str,
        default=DEFAULT_MODALITY_MODE,
        choices=VALID_MODALITY_MODES,
        help="Input modality regime.",
    )
    parser.add_argument(
        "--target-mode",
        type=str,
        default=DEFAULT_TARGET_MODE,
        choices=VALID_TARGET_MODES,
        help="Target definition: allometry_zscore (structural) or spectral_delta_ndmi (moisture).",
    )
    parser.add_argument(
        "--micro-backbone",
        type=str,
        default=DEFAULT_MICRO_BACKBONE,
        choices=VALID_MICRO_BACKBONES,
        help="Micro crown encoder backbone: custom_vit or dinov2_vits14.",
    )
    parser.add_argument(
        "--use-dcm",
        action="store_true",
        default=DEFAULT_USE_DCM,
        help="Enable Dynamic Crown Masking (DCM) in micro attention.",
    )
    parser.add_argument(
        "--use-cpe",
        action="store_true",
        default=DEFAULT_USE_CPE,
        help="Enable centroid-referenced Crown Positional Encoding (CPE).",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument(
        "--run-ablations",
        action="store_true",
        help="Run all 6 modality ablations on identical buffered spatial splits.",
    )
    parser.add_argument(
        "--run-backbone-suite",
        action="store_true",
        help="Run the full 5-part OBIA + DCM/CPE + DINOv2 + Modality ablation suite.",
    )
    args = parser.parse_args()

    if args.run_backbone_suite:
        run_modality_backbone_ablation_suite(
            target_mode=args.target_mode,
            epochs=args.epochs,
            max_train_batches=args.max_train_batches,
            max_eval_batches=args.max_eval_batches,
        )
    elif args.run_ablations:
        run_modality_ablations(
            target_mode=args.target_mode,
            epochs=args.epochs,
            max_train_batches=args.max_train_batches,
        )
    else:
        train_single_experiment(
            modality_mode=args.modality,
            target_mode=args.target_mode,
            epochs=args.epochs,
            max_train_batches=args.max_train_batches,
            max_eval_batches=args.max_eval_batches,
            use_dcm=args.use_dcm,
            use_cpe=args.use_cpe,
            micro_backbone=args.micro_backbone,
        )


if __name__ == "__main__":
    main()
