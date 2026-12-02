import json
from pathlib import Path
from typing import Any, Dict, Optional

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import xgboost as xgb
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from utils.categorical import prepare_categorical_features
from utils.config_loader import load_config
from utils.geospatial import align_gdf_crs
from utils.logger import get_logger

logger = get_logger(__name__)


def _resolve_index_bands(src: rasterio.DatasetReader) -> tuple[int, int, int]:
    """Resolve 0-based band indices for NDVI, NDRE, and NDMI."""
    descriptions = [str(d).strip().upper() if d else "" for d in (src.descriptions or ())]
    if "NDVI" in descriptions and "NDRE" in descriptions and "NDMI" in descriptions:
        return (
            descriptions.index("NDVI"),
            descriptions.index("NDRE"),
            descriptions.index("NDMI"),
        )
    if src.count >= 5:
        return 2, 3, 4
    raise ValueError(
        f"Expected at least 5 bands [B04_Red, B08_NIR, NDVI, NDRE, NDMI] or named descriptions, "
        f"got count={src.count}, descriptions={src.descriptions}"
    )


def ndmi_to_msi(ndmi: np.ndarray, max_val: float = 5.0) -> np.ndarray:
    """
    Exact algebraic identity between NDMI = (B08 - B11) / (B08 + B11) and
    Moisture Stress Index MSI = B11 / B08 = (1 - NDMI) / (1 + NDMI).
    """
    ndmi_arr = np.asarray(ndmi, dtype=np.float64)
    valid = np.isfinite(ndmi_arr)
    out = np.full(ndmi_arr.shape, np.nan, dtype=np.float32)
    if np.any(valid):
        v = np.clip(ndmi_arr[valid], -0.9999, 0.9999)
        out[valid] = np.clip((1.0 - v) / (1.0 + v), 0.0, max_val).astype(np.float32)
    return out


def compute_stand_zonal_stats(
    gdf: gpd.GeoDataFrame, raster_path: Path, prefix: str, default_crs: str = "EPSG:23700"
) -> gpd.GeoDataFrame:
    gdf = align_gdf_crs(gdf, default_crs)

    with rasterio.open(raster_path) as src:
        raster_crs = src.crs or default_crs
        gdf_aligned = gdf.to_crs(raster_crs) if str(gdf.crs) != str(raster_crs) else gdf

        descriptions = [str(d).strip().upper() if d else "" for d in (src.descriptions or ())]
        ndvi_idx, ndre_idx, ndmi_idx = _resolve_index_bands(src)
        msi_idx = descriptions.index("MSI") if "MSI" in descriptions else None
        nmdi_idx = descriptions.index("NMDI") if "NMDI" in descriptions else None

        band_list = [ndvi_idx + 1, ndre_idx + 1, ndmi_idx + 1]
        if msi_idx is not None:
            band_list.append(msi_idx + 1)
        if nmdi_idx is not None:
            band_list.append(nmdi_idx + 1)
        band_indices = tuple(band_list)

        full_win = Window(0, 0, src.width, src.height)
        nodata = src.nodata

        ndvi_means, ndre_means, ndmi_means, msi_means, nmdi_means = [], [], [], [], []
        for geom in gdf_aligned.geometry:
            if geom is None or geom.is_empty:
                ndvi_means.append(np.nan)
                ndre_means.append(np.nan)
                ndmi_means.append(np.nan)
                msi_means.append(np.nan)
                nmdi_means.append(np.nan)
                continue

            raw_win = from_bounds(*geom.bounds, transform=src.transform)
            col_off = max(0, int(np.floor(raw_win.col_off)))
            row_off = max(0, int(np.floor(raw_win.row_off)))
            col_end = min(src.width, int(np.ceil(raw_win.col_off + raw_win.width)))
            row_end = min(src.height, int(np.ceil(raw_win.row_off + raw_win.height)))

            if col_end <= col_off or row_end <= row_off:
                ndvi_means.append(np.nan)
                ndre_means.append(np.nan)
                ndmi_means.append(np.nan)
                msi_means.append(np.nan)
                nmdi_means.append(np.nan)
                continue

            win = Window(col_off, row_off, col_end - col_off, row_end - row_off).intersection(
                full_win
            )
            win_shape = (int(win.height), int(win.width))
            win_transform = src.window_transform(win)

            mask = ~geometry_mask(
                [geom],
                transform=win_transform,
                invert=False,
                out_shape=win_shape,
                all_touched=False,
            )
            if not np.any(mask):
                mask = ~geometry_mask(
                    [geom],
                    transform=win_transform,
                    invert=False,
                    out_shape=win_shape,
                    all_touched=True,
                )

            if not np.any(mask):
                ndvi_means.append(np.nan)
                ndre_means.append(np.nan)
                ndmi_means.append(np.nan)
                msi_means.append(np.nan)
                nmdi_means.append(np.nan)
                continue

            win_data = src.read(band_indices, window=win).astype(np.float32)
            if nodata is not None and not np.isnan(nodata):
                win_data = np.where(np.isclose(win_data, float(nodata)), np.nan, win_data)

            ndvi_vals = win_data[0][mask]
            ndre_vals = win_data[1][mask]
            ndmi_vals = win_data[2][mask]

            cur_pos = 3
            if msi_idx is not None:
                msi_vals = win_data[cur_pos][mask]
                cur_pos += 1
            else:
                msi_vals = ndmi_to_msi(ndmi_vals)

            if nmdi_idx is not None:
                nmdi_vals = win_data[cur_pos][mask]
            else:
                nmdi_vals = np.array([np.nan], dtype=np.float32)

            ndvi_means.append(
                float(np.nanmean(ndvi_vals)) if np.isfinite(ndvi_vals).any() else np.nan
            )
            ndre_means.append(
                float(np.nanmean(ndre_vals)) if np.isfinite(ndre_vals).any() else np.nan
            )
            ndmi_means.append(
                float(np.nanmean(ndmi_vals)) if np.isfinite(ndmi_vals).any() else np.nan
            )
            msi_means.append(float(np.nanmean(msi_vals)) if np.isfinite(msi_vals).any() else np.nan)
            nmdi_means.append(
                float(np.nanmean(nmdi_vals)) if np.isfinite(nmdi_vals).any() else np.nan
            )

    gdf[f"{prefix}_ndvi"] = ndvi_means
    gdf[f"{prefix}_ndre"] = ndre_means
    gdf[f"{prefix}_ndmi"] = ndmi_means
    gdf[f"{prefix}_msi"] = msi_means
    if np.isfinite(nmdi_means).any():
        gdf[f"{prefix}_nmdi"] = nmdi_means
    return gdf


def export_spectral_indices_comparison(
    gdf: gpd.GeoDataFrame,
    output_json_path: Path,
) -> Dict[str, Any]:
    """
    Compare canopy moisture and photosynthetic indices (Delta_NDMI, Delta_MSI, Delta_NDRE, Delta_NDVI)
    across species (FFJ_KOD) and stand age (KOR), following Duero Basin (2026) Section 2.5 & 2.8.
    """
    out = gdf.copy()
    if "delta_ndvi" not in out.columns and {"drought_ndvi", "base_ndvi"}.issubset(out.columns):
        out["delta_ndvi"] = out["drought_ndvi"] - out["base_ndvi"]
    if "delta_msi" not in out.columns and {"drought_msi", "base_msi"}.issubset(out.columns):
        out["delta_msi"] = out["drought_msi"] - out["base_msi"]

    index_cols = [
        c
        for c in ("delta_ndmi", "delta_msi", "delta_ndre", "delta_ndvi", "delta_nmdi")
        if c in out.columns and out[c].notna().any()
    ]

    def _safe_r(col_a: str, col_b: str) -> Optional[float]:
        if col_a not in out.columns or col_b not in out.columns:
            return None
        if col_a == col_b:
            s_col = out[col_a].dropna()
            return 1.0 if len(s_col) >= 5 and s_col.nunique() >= 2 else None
        sub = out[[col_a, col_b]].dropna()
        if len(sub) < 5 or sub[col_a].nunique() < 2 or sub[col_b].nunique() < 2:
            return None
        val = float(spearmanr(sub[col_a], sub[col_b]).statistic)
        return round(val, 6) if np.isfinite(val) else None

    overall_stats: Dict[str, Any] = {}
    for col in index_cols:
        s = out[col].dropna()
        overall_stats[col] = {
            "mean": round(float(s.mean()), 6),
            "std": round(float(s.std()), 6),
            "q25": round(float(s.quantile(0.25)), 6),
            "median": round(float(s.median()), 6),
            "q75": round(float(s.quantile(0.75)), 6),
            "spearman_vs_stand_age_kor": _safe_r(col, "KOR"),
            "spearman_vs_delta_ndmi": _safe_r(col, "delta_ndmi"),
        }

    species_breakdown = []
    if "FFJ_KOD" in out.columns:
        for sp_code, grp in out.groupby("FFJ_KOD"):
            if len(grp) < 5:
                continue
            entry: Dict[str, Any] = {
                "FFJ_KOD": int(sp_code),
                "n_stands": int(len(grp)),
                "mean_age_kor": round(float(grp["KOR"].mean()), 2)
                if "KOR" in grp.columns
                else None,
            }
            for col in index_cols:
                vals = grp[col].dropna()
                entry[f"mean_{col}"] = round(float(vals.mean()), 6) if not vals.empty else None
                entry[f"std_{col}"] = round(float(vals.std()), 6) if len(vals) > 1 else 0.0
            species_breakdown.append(entry)
        species_breakdown.sort(
            key=lambda x: (
                x.get("mean_delta_msi") if x.get("mean_delta_msi") is not None else -999.0
            ),
            reverse=True,
        )

    age_class_breakdown = []
    if "KOR" in out.columns:
        out["age_class_20yr"] = ((out["KOR"] // 20) * 20).astype(int)
        for age_bin, grp in out.groupby("age_class_20yr"):
            if len(grp) < 5:
                continue
            entry = {
                "age_class_20yr": int(age_bin),
                "n_stands": int(len(grp)),
            }
            for col in index_cols:
                vals = grp[col].dropna()
                entry[f"mean_{col}"] = round(float(vals.mean()), 6) if not vals.empty else None
            age_class_breakdown.append(entry)

    report: Dict[str, Any] = {
        "experiment_suite": "stand_spectral_indices_comparison",
        "reference": "Duero Basin (2026) Section 2.5 & 2.8 (MSI = B11/B08 vs NDMI, NDRE, NDVI)",
        "n_stands": int(len(out)),
        "indices_evaluated": index_cols,
        "overall_index_sensitivity": overall_stats,
        "species_sensitivity_ranking": species_breakdown[:15],
        "age_class_sensitivity": age_class_breakdown,
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"Saved stand spectral indices comparison -> {output_json_path}")
    return report


def run_micro_drought_analysis() -> None:
    cfg = load_config()
    root = Path(__file__).resolve().parents[2]
    p_cfg = cfg["micro"]["paths"]
    target_crs = cfg.get("micro", {}).get("crs", "EPSG:23700")
    guard_buffer_m = max(
        50.0, float(cfg.get("micro", {}).get("training", {}).get("guard_buffer_m", 60.0))
    )

    gdf = align_gdf_crs(gpd.read_file(root / p_cfg["forest_units_shp"]), target_crs)

    gdf = compute_stand_zonal_stats(
        gdf, root / p_cfg["s2_drought_tif"], "drought", default_crs=target_crs
    )
    gdf = compute_stand_zonal_stats(
        gdf, root / p_cfg["s2_baseline_tif"], "base", default_crs=target_crs
    )

    gdf["delta_ndmi"] = gdf["drought_ndmi"] - gdf["base_ndmi"]
    gdf["delta_ndre"] = gdf["drought_ndre"] - gdf["base_ndre"]
    gdf["delta_ndvi"] = gdf["drought_ndvi"] - gdf["base_ndvi"]
    gdf["delta_msi"] = gdf["drought_msi"] - gdf["base_msi"]
    if "drought_nmdi" in gdf.columns and "base_nmdi" in gdf.columns:
        gdf["delta_nmdi"] = gdf["drought_nmdi"] - gdf["base_nmdi"]

    valid = gdf.dropna(subset=["delta_ndmi", "delta_ndre", "FFJ_KOD", "KOR"]).copy()
    valid = valid[valid["FFJ_KOD"] > 0].copy()

    indices_comp_path = root / p_cfg.get(
        "spectral_indices_comparison_json",
        "data/03_results/stand_spectral_indices_comparison.json",
    )
    export_spectral_indices_comparison(valid, indices_comp_path)

    q25 = valid["delta_ndmi"].quantile(0.25)
    valid["drought_stressed"] = (valid["delta_ndmi"] <= q25).astype(int)

    feature_cols = [c for c in ["FFJ_KOD", "KOR", "Magassag", "TERULET"] if c in valid.columns]
    numeric_cols = [c for c in feature_cols if c != "FFJ_KOD"]
    X_raw = valid[feature_cols].copy()
    for col in numeric_cols:
        X_raw[col] = X_raw[col].fillna(0.0)
    y = valid["drought_stressed"].values

    centroids = valid.geometry.centroid
    coords = np.column_stack(
        [centroids.x.to_numpy(dtype=np.float64), centroids.y.to_numpy(dtype=np.float64)]
    )
    blocks = (
        np.floor(centroids.x / 1000.0).astype(int).astype(str)
        + "_"
        + np.floor(centroids.y / 1000.0).astype(int).astype(str)
    )

    sgkf = StratifiedGroupKFold(n_splits=5)
    aucs = []
    oof_preds = np.full(len(valid), np.nan, dtype=np.float64)

    for tr, va in sgkf.split(X_raw, y, blocks):
        if guard_buffer_m > 0.0 and len(va) > 0:
            val_tree = cKDTree(coords[va])
            dists, _ = val_tree.query(coords[tr])
            tr_guarded = tr[dists >= guard_buffer_m]
        else:
            tr_guarded = tr

        if len(tr_guarded) == 0 or len(np.unique(y[tr_guarded])) < 2:
            continue

        X_tr, cat_schema = prepare_categorical_features(
            X_raw.iloc[tr_guarded], feature_cols, categorical_cols=["FFJ_KOD"], fit_categories=True
        )
        X_va, _ = prepare_categorical_features(
            X_raw.iloc[va], feature_cols, categorical_cols=["FFJ_KOD"], categories_map=cat_schema
        )

        clf = xgb.XGBClassifier(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.7,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            random_state=42,
            eval_metric="auc",
            enable_categorical=True,
        )
        clf.fit(X_tr, y[tr_guarded])
        preds = clf.predict_proba(X_va)[:, 1]
        oof_preds[va] = preds
        if len(np.unique(y[va])) == 2:
            aucs.append(roc_auc_score(y[va], preds))

    valid["predicted_vulnerability"] = oof_preds
    logger.info(
        f"Stand-level drought CV (StratifiedGroupKFold, guard={guard_buffer_m:.0f}m): "
        f"ROC-AUC = {np.mean(aucs):.4f} +- {np.std(aucs):.4f}"
    )

    out_gpkg = root / p_cfg["output_gpkg"]
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    valid.to_file(out_gpkg, driver="GPKG", layer="rede_sentinel2_drought_stress")
    logger.info(f"Saved spatial stand predictions -> {out_gpkg}")

    top_species = valid["FFJ_KOD"].value_counts().head(8).index
    sub = valid[valid["FFJ_KOD"].isin(top_species)]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    sub.boxplot(column="delta_ndmi", by="FFJ_KOD", ax=ax, grid=False)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Canopy Moisture Anomaly (ΔNDMI: Drought 2022 vs Baseline 2023) by Species Code")
    plt.suptitle("")
    ax.set_xlabel("Species Code (FFJ_KOD)")
    ax.set_ylabel("ΔNDMI (Drought - Baseline)")
    plt.tight_layout()

    out_plot = root / p_cfg["output_plot"]
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_plot)
    plt.close(fig)
    logger.info(f"Saved species response plot -> {out_plot}")


if __name__ == "__main__":
    run_micro_drought_analysis()
