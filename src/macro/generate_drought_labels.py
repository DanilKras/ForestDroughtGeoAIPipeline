from pathlib import Path
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import urllib3
import xarray as xr

from utils.config_loader import load_config
from utils.geospatial import open_stac_catalog, open_terraclimate_zarr
from utils.logger import get_logger

logger = get_logger(__name__)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

VALID_MACRO_TARGET_MODES = ("raw_cwd_quantile", "anomaly_zscore")


def compute_robust_cwd_climatology(
    cwd_yearly_matrix: np.ndarray,
    outlier_z_threshold: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute baseline climatological mean (mu_CWD) and standard deviation (sigma_CWD)
    across historical years (rows = years, cols = sites) after excluding extreme
    drought/wet years with |z| > outlier_z_threshold (CLIMB-FOREST 2026, Section 2.5).
    """
    arr = np.asarray(cwd_yearly_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected 2D (n_years, n_sites) CWD matrix, got shape={arr.shape}")

    init_mu = np.nanmean(arr, axis=0, keepdims=True)
    init_sigma = np.maximum(np.nanstd(arr, axis=0, keepdims=True), 1.0)
    init_z = (arr - init_mu) / init_sigma

    inlier_mask = np.abs(init_z) <= float(outlier_z_threshold)
    valid_counts = np.sum(inlier_mask & np.isfinite(arr), axis=0)

    masked_arr = np.where(inlier_mask, arr, np.nan)
    robust_mu = np.where(
        valid_counts >= 3,
        np.nanmean(masked_arr, axis=0),
        init_mu.squeeze(0),
    )
    robust_sigma = np.where(
        valid_counts >= 3,
        np.nanstd(masked_arr, axis=0),
        init_sigma.squeeze(0),
    )
    robust_sigma = np.maximum(robust_sigma, 1.0)
    return robust_mu.astype(np.float32), robust_sigma.astype(np.float32)


def assign_anomaly_zscore_labels(
    df: pd.DataFrame,
    z_col: str = "z_cwd_t",
    stressed_z_min: float = 1.5,
    resilient_z_max: float = 1.0,
    balance_classes: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Assign binary drought anomaly labels following CLIMB-FOREST (2026):
    - target = 1 when z_CWD,t > stressed_z_min (1.5)
    - target = 0 when |z_CWD,t| <= resilient_z_max (1.0)
    with an automatic quantile fallback if sample size is < 30 per class.
    """
    if z_col not in df.columns:
        raise KeyError(f"Column '{z_col}' not found in DataFrame.")

    z_vals = df[z_col].to_numpy(dtype=np.float64)
    df_pos = df[z_vals > float(stressed_z_min)].copy()
    df_neg = df[np.abs(z_vals) <= float(resilient_z_max)].copy()

    if min(len(df_pos), len(df_neg)) < 30:
        q_high = float(np.nanquantile(z_vals, 0.65))
        q_low = float(np.nanquantile(z_vals, 0.35))
        df_pos = df[z_vals >= q_high].copy()
        df_neg = df[z_vals <= q_low].copy()

    df_pos["target"] = 1
    df_pos["class_description"] = "Drought_Anomaly_Z_Gt_1p5"
    df_neg["target"] = 0
    df_neg["class_description"] = "Drought_Normal_AbsZ_Le_1p0"

    if balance_classes and len(df_pos) > 0 and len(df_neg) > 0:
        n_bal = min(len(df_pos), len(df_neg))
        out = pd.concat(
            [
                df_pos.sample(n_bal, random_state=random_state),
                df_neg.sample(n_bal, random_state=random_state),
            ],
            ignore_index=True,
        )
    else:
        out = pd.concat([df_pos, df_neg], ignore_index=True)
    return out


def _extract_historical_summer_cwd_matrix(
    ds: xr.Dataset,
    lats_da: xr.DataArray,
    lons_da: xr.DataArray,
    start_year: int,
    end_year: int,
    season_start: str = "06-01",
    season_end: str = "08-31",
) -> Tuple[List[int], np.ndarray]:
    years: List[int] = []
    rows: List[np.ndarray] = []
    for yr in range(start_year, end_year + 1):
        s_start = f"{yr}-{season_start}"
        s_end = f"{yr}-{season_end}"
        ds_sub = ds[["ppt", "pet"]].sel(time=slice(s_start, s_end))
        if ds_sub.sizes.get("time", 0) == 0:
            continue
        sampled = ds_sub.sel(lat=lats_da, lon=lons_da, method="nearest").compute()
        cwd_yr = (sampled["pet"].sum(dim="time") - sampled["ppt"].sum(dim="time")).values
        years.append(yr)
        rows.append(cwd_yr.astype(np.float32))
    if not rows:
        raise ValueError(f"No summer CWD slices found for {start_year}..{end_year}")
    return years, np.stack(rows, axis=0)


def extract_drought_resilience_labels(
    target_year: Optional[int] = None,
    target_mode: str = "raw_cwd_quantile",
) -> pd.DataFrame:
    if target_mode not in VALID_MACRO_TARGET_MODES:
        raise ValueError(
            f"Invalid target_mode='{target_mode}'. Must be one of {VALID_MACRO_TARGET_MODES}."
        )

    config = load_config()
    clean_presence_path = Path(config["paths"]["clean_gpkg"])
    processed_dir = Path(config["paths"].get("processed_dir", "data/02_processed"))

    primary_year = int(config["temporal"].get("target_year", 2018))
    year = int(target_year or primary_year)
    baseline_start_year = int(str(config["temporal"].get("baseline_start_date", "1995-01-01"))[:4])
    season_start = config["temporal"].get("target_season_start", "06-01")
    season_end = config["temporal"].get("target_season_end", "08-31")

    if target_mode == "anomaly_zscore":
        output_path = processed_dir / f"features_combined_anomaly_{year}.csv"
    elif year == primary_year:
        output_path = Path(config["paths"]["features_combined"])
    else:
        output_path = processed_dir / f"features_combined_{year}.csv"

    logger.info(f"[{year} | {target_mode}] Loading forest locations from: {clean_presence_path}")
    gdf_forest = gpd.read_file(clean_presence_path, layer="forest_presence")

    if len(gdf_forest) == 0:
        raise ValueError("Forest presence layer is empty.")

    if "obs_id" not in gdf_forest.columns:
        gdf_forest["obs_id"] = [f"obs_{i}" for i in range(len(gdf_forest))]

    catalog = open_stac_catalog(verify_ssl=True, sign_inplace=True)
    ds = open_terraclimate_zarr(catalog)

    summer_start = f"{year}-{season_start}"
    summer_end = f"{year}-{season_end}"
    logger.info(
        f"Extracting hydrothermal indicators (PPT, PET, TMAX) for {summer_start}..{summer_end}..."
    )

    lats_da = xr.DataArray(gdf_forest.geometry.y.values, dims="points")
    lons_da = xr.DataArray(gdf_forest.geometry.x.values, dims="points")

    ds_summer = ds[["ppt", "pet", "tmax"]].sel(time=slice(summer_start, summer_end))
    if ds_summer.sizes["time"] == 0:
        raise ValueError(f"TerraClimate Zarr has no data for {summer_start}..{summer_end}.")

    sampled_summer = ds_summer.sel(lat=lats_da, lon=lons_da, method="nearest").compute()

    ppt_summer = sampled_summer["ppt"].sum(dim="time").values
    pet_summer = sampled_summer["pet"].sum(dim="time").values
    tmax_summer_mean = sampled_summer["tmax"].mean(dim="time").values

    cwd = pet_summer - ppt_summer
    gdf_forest["target_year"] = year
    gdf_forest["summer_ppt_mm"] = ppt_summer
    gdf_forest["summer_pet_mm"] = pet_summer
    gdf_forest["summer_cwd_mm"] = cwd
    gdf_forest["summer_tmax_mean"] = tmax_summer_mean

    if target_mode == "anomaly_zscore":
        hist_years, cwd_hist = _extract_historical_summer_cwd_matrix(
            ds=ds,
            lats_da=lats_da,
            lons_da=lons_da,
            start_year=baseline_start_year,
            end_year=year - 1,
            season_start=season_start,
            season_end=season_end,
        )
        mu_cwd, sigma_cwd = compute_robust_cwd_climatology(cwd_hist, outlier_z_threshold=1.5)
        gdf_forest["cwd_clim_mu_mm"] = mu_cwd
        gdf_forest["cwd_clim_sigma_mm"] = sigma_cwd
        gdf_forest["z_cwd_t"] = ((cwd - mu_cwd) / sigma_cwd).astype(np.float32)

        yr_to_row: Dict[int, np.ndarray] = dict(zip(hist_years, cwd_hist))
        if (year - 1) in yr_to_row:
            gdf_forest["z_cwd_lag1"] = ((yr_to_row[year - 1] - mu_cwd) / sigma_cwd).astype(
                np.float32
            )
        else:
            gdf_forest["z_cwd_lag1"] = np.zeros(len(gdf_forest), dtype=np.float32)

        if (year - 2) in yr_to_row:
            gdf_forest["z_cwd_lag2"] = ((yr_to_row[year - 2] - mu_cwd) / sigma_cwd).astype(
                np.float32
            )
        else:
            gdf_forest["z_cwd_lag2"] = np.zeros(len(gdf_forest), dtype=np.float32)

        df_balanced = assign_anomaly_zscore_labels(
            gdf_forest,
            z_col="z_cwd_t",
            stressed_z_min=1.5,
            resilient_z_max=1.0,
            balance_classes=True,
            random_state=42,
        )
    else:
        q_low = float(np.nanquantile(cwd, 0.40))
        q_high = float(np.nanquantile(cwd, 0.60))

        logger.info(
            f"[{year}] Summer CWD (exposure proxy = PET - PPT) range: "
            f"[{np.nanmin(cwd):.1f}, {np.nanmax(cwd):.1f}] mm. "
            f"Thresholds: Q40 = {q_low:.1f} mm, Q60 = {q_high:.1f} mm"
        )

        df_vulnerable = gdf_forest[gdf_forest["summer_cwd_mm"] >= q_high].copy()
        df_vulnerable["target"] = 1
        df_vulnerable["class_description"] = "Drought_Exposure_High_CWD_Q60"

        df_resilient = gdf_forest[gdf_forest["summer_cwd_mm"] <= q_low].copy()
        df_resilient["target"] = 0
        df_resilient["class_description"] = "Drought_Exposure_Low_CWD_Q40"

        n_samples = min(len(df_vulnerable), len(df_resilient))
        if n_samples < 50:
            logger.warning(
                "Quantile partitioning produced too few observations. Applying median split..."
            )
            median_cwd = float(np.nanmedian(cwd))
            df_vulnerable = gdf_forest[gdf_forest["summer_cwd_mm"] >= median_cwd].copy()
            df_vulnerable["target"] = 1
            df_vulnerable["class_description"] = "Drought_Exposure_High_CWD_Median"

            df_resilient = gdf_forest[gdf_forest["summer_cwd_mm"] < median_cwd].copy()
            df_resilient["target"] = 0
            df_resilient["class_description"] = "Drought_Exposure_Low_CWD_Median"
            n_samples = min(len(df_vulnerable), len(df_resilient))

        df_balanced = pd.concat(
            [
                df_vulnerable.sample(n_samples, random_state=42),
                df_resilient.sample(n_samples, random_state=42),
            ],
            ignore_index=True,
        )

    df_balanced["lat"] = df_balanced.geometry.y
    df_balanced["lon"] = df_balanced.geometry.x

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_balanced.to_csv(output_path, index=False)

    logger.info(
        f"[{year} | {target_mode}] Balanced dataset saved: {len(df_balanced)} observations."
    )
    return df_balanced


if __name__ == "__main__":
    cfg = load_config()
    years_to_build = [cfg["temporal"]["target_year"]] + cfg["temporal"].get("validation_years", [])
    for yr in dict.fromkeys(years_to_build):
        extract_drought_resilience_labels(target_year=yr)
