from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin
from shapely.geometry import box

from run_pipeline import PIPELINE_MODULES
from src.micro.chm_generator import generate_canopy_height_model
from src.micro.model import MultiScaleForestFusion
from src.micro.stand_drought_analysis import compute_stand_zonal_stats
from src.micro.tree_dataset import MultiScaleTreeDataset
from utils.config_loader import load_config


def test_run_pipeline_modules_exist() -> None:
    for mod in PIPELINE_MODULES:
        rel_path = Path(*mod.split(".")).with_suffix(".py")
        assert rel_path.exists(), f"Missing pipeline module: {rel_path}"


def test_micro_config_keys_and_channels() -> None:
    cfg = load_config()
    micro = cfg["micro"]
    assert micro["crs"] == "EPSG:23700"
    for key in [
        "forest_units_shp",
        "crown_polygons_shp",
        "annotated_crowns_gpkg",
        "ortho_tif",
        "chm_tif",
        "drm_tif",
        "s2_drought_tif",
        "s2_baseline_tif",
        "output_gpkg",
        "output_predictions_gpkg",
    ]:
        assert key in micro["paths"], f"Missing micro.paths.{key}"
    assert "output_composite" in micro["sentinel"]
    assert micro["training"]["micro_in_chans"] == 4
    assert micro["training"]["meso_in_chans"] == 6


def test_compute_stand_zonal_stats_uses_correct_bands_and_nodata(tmp_path: Path) -> None:
    raster_path = tmp_path / "s2_5band.tif"
    transform = from_origin(500000.0, 250000.0, 10.0, 10.0)
    arr = np.zeros((5, 4, 4), dtype=np.float32)
    arr[0, :, :] = 1500.0
    arr[1, :, :] = 4000.0
    arr[2, :, :] = 0.72
    arr[3, :, :] = 0.41
    arr[4, :, :] = 0.25
    arr[:, 0, 0] = -9999.0

    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=5,
        dtype=rasterio.float32,
        crs="EPSG:23700",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(arr)
        for idx, name in enumerate(["B04_Red", "B08_NIR", "NDVI", "NDRE", "NDMI"], start=1):
            dst.set_band_description(idx, name)

    poly = box(500000.0, 249960.0, 500040.0, 250000.0)
    gdf = gpd.GeoDataFrame({"id": [1], "geometry": [poly]}, crs="EPSG:23700")

    res = compute_stand_zonal_stats(gdf, raster_path, prefix="test")
    assert np.isclose(res["test_ndvi"].iloc[0], 0.72, atol=1e-4)
    assert np.isclose(res["test_ndre"].iloc[0], 0.41, atol=1e-4)
    assert np.isclose(res["test_ndmi"].iloc[0], 0.25, atol=1e-4)


def test_chm_generator_preserves_nodata(tmp_path: Path) -> None:
    dfm_path = tmp_path / "dfm.tif"
    ddm_path = tmp_path / "ddm.tif"
    chm_path = tmp_path / "chm.tif"
    transform = from_origin(500000.0, 250000.0, 1.0, 1.0)

    dfm = np.array([[120.0, 105.0], [-9999.0, 180.0]], dtype=np.float32)
    ddm = np.array([[100.0, 110.0], [100.0, 100.0]], dtype=np.float32)

    profile = {
        "driver": "GTiff",
        "height": 2,
        "width": 2,
        "count": 1,
        "dtype": rasterio.float32,
        "crs": "EPSG:23700",
        "transform": transform,
        "nodata": -9999.0,
    }
    with rasterio.open(dfm_path, "w", **profile) as dst:
        dst.write(dfm, 1)
    with rasterio.open(ddm_path, "w", **profile) as dst:
        dst.write(ddm, 1)

    generate_canopy_height_model(dfm_path, ddm_path, chm_path)

    with rasterio.open(chm_path) as src:
        out = src.read(1)
        assert src.crs.to_string() == "EPSG:23700"
        assert src.nodata == -9999.0
        assert np.isclose(out[0, 0], 20.0)
        assert np.isclose(out[0, 1], 0.0)
        assert np.isclose(out[1, 0], -9999.0)
        assert np.isclose(out[1, 1], 0.0)


def test_multiscale_dataset_6band_and_fusion_forward(tmp_path: Path) -> None:
    ortho_path = tmp_path / "ortho.tif"
    chm_path = tmp_path / "chm.tif"
    sentinel_path = tmp_path / "sentinel6.tif"
    crowns_path = tmp_path / "crowns.gpkg"

    ortho_t = from_origin(500000.0, 250000.0, 0.2, 0.2)
    with rasterio.open(
        ortho_path,
        "w",
        driver="GTiff",
        height=250,
        width=250,
        count=3,
        dtype=rasterio.uint8,
        crs="EPSG:23700",
        transform=ortho_t,
    ) as dst:
        dst.write(np.full((3, 250, 250), 128, dtype=np.uint8))

    chm_t = from_origin(500000.0, 250000.0, 1.0, 1.0)
    with rasterio.open(
        chm_path,
        "w",
        driver="GTiff",
        height=50,
        width=50,
        count=1,
        dtype=rasterio.float32,
        crs="EPSG:23700",
        transform=chm_t,
        nodata=-9999.0,
    ) as dst:
        dst.write(np.full((1, 50, 50), 25.0, dtype=np.float32))

    s2_t = from_origin(500000.0, 250000.0, 10.0, 10.0)
    s2_arr = np.zeros((6, 5, 5), dtype=np.float32)
    s2_arr[0] = 1500.0
    s2_arr[1] = 4000.0
    s2_arr[2] = 0.50
    s2_arr[3] = 0.20
    s2_arr[4] = -9.0
    s2_arr[5] = -16.0
    with rasterio.open(
        sentinel_path,
        "w",
        driver="GTiff",
        height=5,
        width=5,
        count=6,
        dtype=rasterio.float32,
        crs="EPSG:23700",
        transform=s2_t,
        nodata=-9999.0,
    ) as dst:
        dst.write(s2_arr)

    gdf = gpd.GeoDataFrame(
        {
            "ID": [1, 2],
            "FFJ_KOD": [111, 931],
            "proxy_stress_label": [0.0, 1.0],
            "cr_zscore": [0.1, -2.0],
            "split": ["train", "test"],
            "geometry": [
                box(500020.0, 249970.0, 500030.0, 249980.0),
                box(500022.0, 249972.0, 500028.0, 249978.0),
            ],
        },
        crs="EPSG:23700",
    )
    gdf.to_file(crowns_path, driver="GPKG")

    ds_test = MultiScaleTreeDataset(
        crowns_path=crowns_path,
        ortho_path=ortho_path,
        chm_path=chm_path,
        sentinel_path=sentinel_path,
        split="test",
        meso_in_chans=6,
        expected_crs="EPSG:23700",
    )
    assert len(ds_test.species_to_idx) == 2
    sample = ds_test[0]
    assert sample["micro"].shape == (4, 32, 32)
    assert sample["meso"].shape == (6, 5, 5)
    assert torch.isclose(sample["meso"][0].mean(), torch.tensor(0.05), atol=1e-4)
    assert torch.isclose(sample["meso"][1].mean(), torch.tensor(0.30), atol=1e-4)
    assert torch.isclose(sample["meso"][2].mean(), torch.tensor(0.75), atol=1e-4)
    assert torch.isclose(sample["meso"][3].mean(), torch.tensor(0.60), atol=1e-4)
    assert torch.isclose(sample["meso"][4].mean(), torch.tensor(0.60), atol=1e-4)
    assert torch.isclose(sample["meso"][5].mean(), torch.tensor(0.40), atol=1e-4)

    model = MultiScaleForestFusion(num_species=len(ds_test.species_to_idx), meso_in_chans=6)
    out = model(sample["micro"].unsqueeze(0), sample["meso"].unsqueeze(0), return_attention=True)
    assert out["stress_logits"].shape == (1,)
    assert out["cls_cross_attn"].shape == (1, 4, 25)

    with pytest.raises(ValueError, match="CRS mismatch"):
        MultiScaleTreeDataset(
            crowns_path=crowns_path,
            ortho_path=ortho_path,
            chm_path=chm_path,
            sentinel_path=sentinel_path,
            expected_crs="EPSG:3035",
        )

    ds_test.close()
    assert ds_test.ortho_src is None
    assert ds_test.chm_src is None
    assert ds_test.s2_src is None
    assert ds_test._pid is None


def test_tree_dataset_species_idx_clamping(tmp_path: Path) -> None:
    ortho_path = tmp_path / "ortho.tif"
    chm_path = tmp_path / "chm.tif"
    sentinel_path = tmp_path / "sentinel6.tif"
    crowns_path = tmp_path / "crowns.gpkg"

    with rasterio.open(
        ortho_path,
        "w",
        driver="GTiff",
        height=50,
        width=50,
        count=3,
        dtype=rasterio.uint8,
        crs="EPSG:23700",
        transform=from_origin(500000.0, 250000.0, 0.2, 0.2),
    ) as dst:
        dst.write(np.zeros((3, 50, 50), dtype=np.uint8))
    with rasterio.open(
        chm_path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype=rasterio.float32,
        crs="EPSG:23700",
        transform=from_origin(500000.0, 250000.0, 1.0, 1.0),
    ) as dst:
        dst.write(np.full((1, 10, 10), 10.0, dtype=np.float32))
    with rasterio.open(
        sentinel_path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=6,
        dtype=rasterio.float32,
        crs="EPSG:23700",
        transform=from_origin(500000.0, 250000.0, 10.0, 10.0),
    ) as dst:
        dst.write(np.zeros((6, 2, 2), dtype=np.float32))

    gdf = gpd.GeoDataFrame(
        {"ID": [1], "FFJ_KOD": [111], "geometry": [box(500002.0, 249994.0, 500004.0, 249996.0)]},
        crs="EPSG:23700",
    )
    gdf.to_file(crowns_path, driver="GPKG")

    ds = MultiScaleTreeDataset(
        crowns_path=crowns_path,
        ortho_path=ortho_path,
        chm_path=chm_path,
        sentinel_path=sentinel_path,
        species_to_idx={"111": 99, "__UNK__": 1},
        expected_crs="EPSG:23700",
    )
    try:
        idx_clamped = ds._lookup_species_idx(111)
        assert 0 <= idx_clamped < len(ds.species_to_idx)
        assert idx_clamped == 1
        assert ds._lookup_species_idx("unseen") == 1
    finally:
        ds.close()

    ds_empty = MultiScaleTreeDataset(
        crowns_path=crowns_path,
        ortho_path=ortho_path,
        chm_path=chm_path,
        sentinel_path=sentinel_path,
        species_to_idx={},
        expected_crs="EPSG:23700",
    )
    try:
        assert ds_empty._lookup_species_idx(111) == 0
    finally:
        ds_empty.close()


def test_evaluate_test_set_handles_empty_test_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    from src.micro.inference import evaluate_test_set

    ortho_path = tmp_path / "ortho.tif"
    chm_path = tmp_path / "chm.tif"
    sentinel_path = tmp_path / "sentinel6.tif"
    crowns_path = tmp_path / "crowns.gpkg"
    ckpt_path = tmp_path / "model.pt"
    out_gpkg = tmp_path / "empty_preds.gpkg"

    with rasterio.open(
        ortho_path,
        "w",
        driver="GTiff",
        height=50,
        width=50,
        count=3,
        dtype=rasterio.uint8,
        crs="EPSG:23700",
        transform=from_origin(500000.0, 250000.0, 0.2, 0.2),
    ) as dst:
        dst.write(np.zeros((3, 50, 50), dtype=np.uint8))
    with rasterio.open(
        chm_path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype=rasterio.float32,
        crs="EPSG:23700",
        transform=from_origin(500000.0, 250000.0, 1.0, 1.0),
    ) as dst:
        dst.write(np.full((1, 10, 10), 10.0, dtype=np.float32))
    with rasterio.open(
        sentinel_path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=6,
        dtype=rasterio.float32,
        crs="EPSG:23700",
        transform=from_origin(500000.0, 250000.0, 10.0, 10.0),
    ) as dst:
        dst.write(np.zeros((6, 2, 2), dtype=np.float32))

    gdf = gpd.GeoDataFrame(
        {
            "ID": [1],
            "FFJ_KOD": [111],
            "proxy_stress_label": [0.0],
            "cr_zscore": [0.1],
            "split": ["train"],
            "geometry": [box(500002.0, 249994.0, 500004.0, 249996.0)],
        },
        crs="EPSG:23700",
    )
    gdf.to_file(crowns_path, driver="GPKG")

    model = MultiScaleForestFusion(num_species=2, meso_in_chans=6)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "species_to_idx": {"111": 0, "__UNK__": 1},
            "val_best_threshold": 0.5,
        },
        ckpt_path,
    )

    monkeypatch.setattr(
        "src.micro.inference.load_config",
        lambda: {
            "micro": {
                "crs": "EPSG:23700",
                "paths": {
                    "annotated_crowns_gpkg": str(crowns_path),
                    "ortho_tif": str(ortho_path),
                    "chm_tif": str(chm_path),
                    "output_predictions_gpkg": str(out_gpkg),
                },
                "sentinel": {
                    "output_composite": str(sentinel_path),
                    "s2_l2a_baseline_04_offset": 1000.0,
                },
                "training": {
                    "micro_in_chans": 4,
                    "meso_in_chans": 6,
                    "micro_size_px": 32,
                    "meso_size_px": 5,
                    "meso_window_m": 50.0,
                    "embed_dim": 128,
                    "num_heads": 4,
                    "vit_depth": 4,
                    "patch_size": 4,
                },
            }
        },
    )
    monkeypatch.setattr("src.micro.inference.PROJECT_ROOT", tmp_path)

    with caplog.at_level(logging.WARNING):
        evaluate_test_set(model_path=ckpt_path)

    assert "Test split is empty" in caplog.text
    assert out_gpkg.exists()
    out_gdf = gpd.read_file(out_gpkg, layer="test_crown_stress")
    assert len(out_gdf) == 0


def test_sentinel_extractor_signs_urls_with_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import datetime
    import logging

    from src.micro import sentinel_extractor as se_mod

    band_files: dict[str, Path] = {}
    for band, val in [("B04", 1500.0), ("B05", 2000.0), ("B08", 4000.0), ("B11", 2500.0)]:
        p = tmp_path / f"{band}.tif"
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            height=4,
            width=4,
            count=1,
            dtype=rasterio.float32,
            crs="EPSG:23700",
            transform=from_origin(500000.0, 250000.0, 10.0, 10.0),
        ) as dst:
            dst.write(np.full((1, 4, 4), val, dtype=np.float32))
        band_files[band] = p

    class _Asset:
        def __init__(self, href: str) -> None:
            self.href = href

    class _Item:
        def __init__(self) -> None:
            self.id = "S2_TEST_SCENE"
            self.datetime = datetime.datetime(2022, 7, 15, tzinfo=datetime.timezone.utc)
            self.assets = {k: _Asset(str(v)) for k, v in band_files.items()}

    monkeypatch.setattr(se_mod, "open_stac_catalog", lambda **_kw: object())
    extractor = se_mod.SentinelExtractor(
        {
            "micro": {
                "sentinel": {"max_cloud_cover": 10, "collection_s2": "sentinel-2-l2a"},
                "paths": {},
            }
        }
    )
    monkeypatch.setattr(extractor, "fetch_sentinel2_item", lambda *_a: _Item())

    signed_calls: list[str] = []

    def _mock_sign(href: str) -> str:
        signed_calls.append(href)
        if href.endswith("B05.tif"):
            raise RuntimeError("mock sign failure")
        return href

    monkeypatch.setattr(se_mod.planetary_computer, "sign", _mock_sign)

    out_tif = tmp_path / "composite.tif"
    with caplog.at_level(logging.WARNING):
        extractor.export_period_composite(
            date_range="2022-07-01/2022-07-31",
            output_path=out_tif,
            bbox_wgs84=(17.0, 47.0, 17.1, 47.1),
            dst_crs="EPSG:23700",
            bounds=(500000.0, 249960.0, 500040.0, 250000.0),
            res=10.0,
        )

    assert len(signed_calls) == 4
    assert "Planetary Computer URL signing failed" in caplog.text
    assert out_tif.exists()


def test_corrupt_norm_stats_logs_warning_in_train_get_dataloaders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    from src.micro import train as train_mod

    ortho_path = tmp_path / "ortho.tif"
    chm_path = tmp_path / "chm.tif"
    sentinel_path = tmp_path / "sentinel6.tif"
    crowns_path = tmp_path / "crowns.gpkg"
    sp_path = tmp_path / "species.json"
    norm_path = tmp_path / "norm_stats.json"
    norm_path.write_text("{corrupt json", encoding="utf-8")

    with rasterio.open(
        ortho_path,
        "w",
        driver="GTiff",
        height=50,
        width=50,
        count=3,
        dtype=rasterio.uint8,
        crs="EPSG:23700",
        transform=from_origin(500000.0, 250000.0, 0.2, 0.2),
    ) as dst:
        dst.write(np.full((3, 50, 50), 100, dtype=np.uint8))
    with rasterio.open(
        chm_path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype=rasterio.float32,
        crs="EPSG:23700",
        transform=from_origin(500000.0, 250000.0, 1.0, 1.0),
    ) as dst:
        dst.write(np.full((1, 10, 10), 15.0, dtype=np.float32))
    with rasterio.open(
        sentinel_path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=6,
        dtype=rasterio.float32,
        crs="EPSG:23700",
        transform=from_origin(500000.0, 250000.0, 10.0, 10.0),
    ) as dst:
        dst.write(np.zeros((6, 2, 2), dtype=np.float32))

    gdf = gpd.GeoDataFrame(
        {
            "ID": [1, 2],
            "FFJ_KOD": [111, 111],
            "proxy_stress_label": [0.0, 1.0],
            "cr_zscore": [0.2, -1.8],
            "split": ["train", "val"],
            "geometry": [
                box(500002.0, 249994.0, 500004.0, 249996.0),
                box(500003.0, 249994.0, 500005.0, 249996.0),
            ],
        },
        crs="EPSG:23700",
    )
    gdf.to_file(crowns_path, driver="GPKG")

    monkeypatch.setattr(train_mod, "CROWNS_PATH", crowns_path)
    monkeypatch.setattr(train_mod, "ORTHO_PATH", ortho_path)
    monkeypatch.setattr(train_mod, "CHM_PATH", chm_path)
    monkeypatch.setattr(train_mod, "SENTINEL_PATH", sentinel_path)
    monkeypatch.setattr(train_mod, "SPECIES_MAPPING_PATH", sp_path)
    monkeypatch.setattr(train_mod, "NORM_STATS_PATH", norm_path)

    with caplog.at_level(logging.WARNING):
        train_loader, val_loader, *_ = train_mod.get_dataloaders()

    train_loader.dataset.close()
    val_loader.dataset.close()
    assert "Failed to parse existing" in caplog.text
    assert "channels" in norm_path.read_text(encoding="utf-8")


def test_join_crowns_to_stands_preserves_multiple_crowns_per_stand() -> None:
    from src.micro.prepare_spatial_dataset import join_crowns_to_stands

    stand_poly = box(500000.0, 250000.0, 500100.0, 250100.0)
    gdf_stands = gpd.GeoDataFrame(
        {
            "FFJ_KOD": [111],
            "KOR": [65],
            "EGO_KOD": [1],
            "TAG": [12],
            "RESZLETKOD": ["A"],
            "TERULET": [1.0],
            "geometry": [stand_poly],
        },
        crs="EPSG:23700",
    )

    crowns = [box(500010.0 + i * 10.0, 250010.0, 500016.0 + i * 10.0, 250016.0) for i in range(5)]
    gdf_crowns = gpd.GeoDataFrame(
        {
            "ID": [1, 2, 3, 4, 5],
            "FFJ_KOD": [np.nan, np.nan, np.nan, np.nan, np.nan],
            "geometry": crowns,
        },
        crs="EPSG:23700",
    )

    joined = join_crowns_to_stands(gdf_crowns, gdf_stands, expected_crs="EPSG:23700")
    assert len(joined) == 5
    assert "FFJ_KOD_x" not in joined.columns
    assert "FFJ_KOD_y" not in joined.columns
    assert (joined["FFJ_KOD"] == 111).all()
    assert (joined["KOR"] == 65).all()


def test_latitude_adjusted_slope_derivatives_and_windowed_zonal_stats(tmp_path: Path) -> None:
    from utils.geospatial import terrain_metrics_from_3x3

    win_ew = np.array(
        [
            [100.0, 105.0, 110.0],
            [100.0, 105.0, 110.0],
            [100.0, 105.0, 110.0],
        ],
        dtype=np.float32,
    )
    _, slope_eq, _, _ = terrain_metrics_from_3x3(
        win_ew, lat_deg=0.0, res_deg=(1.0 / 3600.0, 1.0 / 3600.0)
    )
    _, slope_60n, _, _ = terrain_metrics_from_3x3(
        win_ew, lat_deg=60.0, res_deg=(1.0 / 3600.0, 1.0 / 3600.0)
    )
    assert slope_60n > slope_eq
    assert np.isclose(np.tan(np.radians(slope_60n)) / np.tan(np.radians(slope_eq)), 2.0, rtol=1e-2)

    raster_path = tmp_path / "s2_narrow.tif"
    transform = from_origin(500000.0, 250000.0, 10.0, 10.0)
    arr = np.zeros((5, 4, 4), dtype=np.float32)
    arr[2, :, :] = 0.68  # NDVI
    arr[3, :, :] = 0.35  # NDRE
    arr[4, :, :] = 0.19  # NDMI
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=5,
        dtype=rasterio.float32,
        crs="EPSG:23700",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(arr)
        for idx, name in enumerate(["B04_Red", "B08_NIR", "NDVI", "NDRE", "NDMI"], start=1):
            dst.set_band_description(idx, name)

    narrow_poly = box(500000.5, 249998.5, 500001.5, 249999.5)
    gdf_narrow = gpd.GeoDataFrame({"id": [1], "geometry": [narrow_poly]}, crs="EPSG:23700")
    res_narrow = compute_stand_zonal_stats(gdf_narrow, raster_path, prefix="narrow")
    assert np.isclose(res_narrow["narrow_ndvi"].iloc[0], 0.68, atol=1e-4)
    assert np.isclose(res_narrow["narrow_ndmi"].iloc[0], 0.19, atol=1e-4)


def test_visualize_denormalizes_channel_stats_and_scl_masking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime

    from src.micro import sentinel_extractor as se_mod
    from src.micro.visualize import _denormalize_tensor, plot_tree_attention_audit

    raw_t = torch.full((4, 8, 8), -1.0, dtype=torch.float32)
    denorm_t = _denormalize_tensor(raw_t, [0.5, 0.5, 0.5, 0.4], [0.2, 0.2, 0.2, 0.1])
    assert torch.allclose(denorm_t[:3], torch.full((3, 8, 8), 0.3))
    assert torch.allclose(denorm_t[3], torch.full((8, 8), 0.3))

    fig_path = tmp_path / "attn_audit.png"
    plot_tree_attention_audit(
        micro_tensor=torch.zeros((4, 32, 32)),
        meso_tensor=torch.zeros((6, 5, 5)),
        attn_weights=torch.full((4, 25), 1.0 / 25.0),
        pred_prob=0.75,
        true_label=1,
        save_path=fig_path,
        channel_stats={
            "micro_mean": [0.4, 0.4, 0.4, 0.3],
            "micro_std": [0.2, 0.2, 0.2, 0.1],
            "meso_mean": [0.1, 0.3, 0.7, 0.6, 0.5, 0.4],
            "meso_std": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        },
    )
    assert fig_path.exists()
    band_files: dict[str, Path] = {}
    for band, val in [("B04", 1500.0), ("B05", 2000.0), ("B08", 4000.0), ("B11", 2500.0)]:
        p = tmp_path / f"scl_{band}.tif"
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype=rasterio.float32,
            crs="EPSG:23700",
            transform=from_origin(500000.0, 250000.0, 10.0, 10.0),
        ) as dst:
            dst.write(np.full((1, 2, 2), val, dtype=np.float32))
        band_files[band] = p

    scl_p = tmp_path / "SCL.tif"
    scl_arr = np.array([[[9, 4], [3, 4]]], dtype=np.uint8)  # 9=cloud, 3=shadow, 4=vegetation
    with rasterio.open(
        scl_p,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype=rasterio.uint8,
        crs="EPSG:23700",
        transform=from_origin(500000.0, 250000.0, 10.0, 10.0),
    ) as dst:
        dst.write(scl_arr)
    band_files["SCL"] = scl_p

    class _Asset:
        def __init__(self, href: str) -> None:
            self.href = href

    class _Item:
        def __init__(self) -> None:
            self.id = "S2_SCL_SCENE"
            self.datetime = datetime.datetime(2022, 7, 15, tzinfo=datetime.timezone.utc)
            self.assets = {k: _Asset(str(v)) for k, v in band_files.items()}

    monkeypatch.setattr(se_mod, "open_stac_catalog", lambda **_kw: object())
    monkeypatch.setattr(se_mod.planetary_computer, "sign", lambda h: h)
    extractor = se_mod.SentinelExtractor(
        {
            "micro": {
                "sentinel": {"max_cloud_cover": 10, "collection_s2": "sentinel-2-l2a"},
                "paths": {},
            }
        }
    )
    monkeypatch.setattr(extractor, "fetch_sentinel2_item", lambda *_a: _Item())

    out_scl_tif = tmp_path / "composite_scl.tif"
    extractor.export_period_composite(
        date_range="2022-07-01/2022-07-31",
        output_path=out_scl_tif,
        bbox_wgs84=(17.0, 47.0, 17.1, 47.1),
        dst_crs="EPSG:23700",
        bounds=(500000.0, 249980.0, 500020.0, 250000.0),
        res=10.0,
    )
    with rasterio.open(out_scl_tif) as src_out:
        ndmi_band = src_out.read(5)
        assert np.isclose(ndmi_band[0, 0], -9999.0)  # SCL=9 cloud masked
        assert np.isclose(ndmi_band[1, 0], -9999.0)  # SCL=3 shadow masked
        assert ndmi_band[0, 1] > -1.0  # SCL=4 valid vegetation


def test_dcm_token_masking_and_cpe_radial_encoding() -> None:
    from shapely.geometry import Point

    from src.micro.model import CrownPositionalEncoding, MultiScaleForestFusion
    from src.micro.tree_dataset import rasterize_crown_mask_tokens

    crown_poly = box(500002.2, 249996.2, 500004.2, 249998.2)
    px_mask, tok_mask = rasterize_crown_mask_tokens(
        geom=crown_poly,
        minx=500000.0,
        miny=249994.0,
        maxx=500006.4,
        maxy=250000.4,
        micro_size_px=32,
        patch_size=4,
    )
    assert px_mask.shape == (32, 32)
    assert tok_mask.shape == (8, 8)
    assert bool(tok_mask[3, 3]) and bool(tok_mask[4, 4])
    assert not bool(tok_mask[0, 0]) and not bool(tok_mask[7, 7])

    tiny_pt = Point(499000.0, 249000.0)
    _, fallback_mask = rasterize_crown_mask_tokens(
        geom=tiny_pt,
        minx=500000.0,
        miny=249994.0,
        maxx=500006.4,
        maxy=250000.4,
        micro_size_px=32,
        patch_size=4,
    )
    assert int(fallback_mask.sum().item()) >= 1

    cpe = CrownPositionalEncoding(grid_size=8, embed_dim=64)
    rel_coords = cpe.rel_coords.reshape(8, 8, 3)
    r_center = float(rel_coords[3, 3, 2].item())
    r_corner = float(rel_coords[0, 0, 2].item())
    assert r_corner > r_center
    pe_out = cpe(batch_size=2, crown_mask=tok_mask.unsqueeze(0).expand(2, -1, -1))
    assert pe_out.shape == (2, 65, 64)

    torch.manual_seed(42)
    model_dcm = MultiScaleForestFusion(
        embed_dim=64,
        num_heads=4,
        vit_depth=2,
        num_species=3,
        use_dcm=True,
        use_cpe=True,
        micro_backbone="custom_vit",
    )
    model_dcm.eval()
    micro_in = torch.randn(1, 4, 32, 32, requires_grad=True)
    meso_in = torch.randn(1, 6, 5, 5)
    out = model_dcm(
        micro_in,
        meso_in,
        crown_mask=tok_mask.reshape(1, -1),
        return_attention=True,
    )
    out["stress_logits"].sum().backward()
    assert micro_in.grad is not None
    corner_grad_norm = float(micro_in.grad[0, :, :4, :4].abs().sum().item())
    center_grad_norm = float(micro_in.grad[0, :, 12:20, 12:20].abs().sum().item())
    assert corner_grad_norm == 0.0
    assert center_grad_norm > 0.0


def test_dinov2_vits14_backbone_and_differential_lr() -> None:
    from src.micro.model import MultiScaleForestFusion
    from src.micro.train import DINOV2_BACKBONE_LR, LR, _build_optimizer

    model_dino = MultiScaleForestFusion(
        embed_dim=64,
        num_heads=4,
        vit_depth=2,
        num_species=4,
        use_dcm=True,
        use_cpe=True,
        micro_backbone="dinov2_vits14",
        dinov2_pretrained=False,
    )
    opt = _build_optimizer(model_dino)
    assert len(opt.param_groups) == 2
    lrs = sorted([float(pg["lr"]) for pg in opt.param_groups])
    assert np.isclose(lrs[0], DINOV2_BACKBONE_LR)
    assert np.isclose(lrs[1], LR)

    micro = torch.randn(2, 4, 32, 32)
    meso = torch.randn(2, 6, 5, 5)
    mask = torch.ones((2, 64), dtype=torch.bool)
    out = model_dino(micro, meso, crown_mask=mask)
    assert out["stress_logits"].shape == (2,)


def test_msi_calculation_and_four_quadrant_classification(tmp_path: Path) -> None:
    import pandas as pd

    from src.micro.multiscale_coupling import classify_structure_function_quadrants
    from src.micro.sentinel_extractor import compute_moisture_stress_index, compute_nmdi
    from src.micro.stand_drought_analysis import ndmi_to_msi

    swir_b11 = np.array([[2500.0, 1500.0]], dtype=np.float32)
    nir_b08 = np.array([[5000.0, 3000.0]], dtype=np.float32)
    swir2_b12 = np.array([[1500.0, 1000.0]], dtype=np.float32)

    msi = compute_moisture_stress_index(swir_b11, nir_b08)
    assert np.allclose(msi, np.array([[0.5, 0.5]], dtype=np.float32), atol=1e-5)

    ndmi = (nir_b08 - swir_b11) / (nir_b08 + swir_b11)
    msi_from_ndmi = ndmi_to_msi(ndmi)
    assert np.allclose(msi_from_ndmi, msi, atol=1e-4)

    nmdi = compute_nmdi(nir_b08, swir_b11, swir2_b12)
    expected_nmdi_0 = (5000.0 - (2500.0 - 1500.0)) / (5000.0 + (2500.0 - 1500.0))
    assert np.isclose(nmdi[0, 0], expected_nmdi_0, atol=1e-5)

    df_stands = pd.DataFrame(
        {
            "stand_id": ["1_10_A", "1_10_B", "1_10_C", "1_10_D"],
            "FFJ_KOD": [111, 111, 211, 211],
            "KOR": [60, 70, 80, 90],
            "mean_cr_zscore": [0.8, 0.7, -1.2, -1.5],
            "delta_ndmi": [0.05, -0.12, 0.04, -0.15],
            "hierarchical_risk_index": [0.20, 0.55, 0.48, 0.88],
        }
    )
    quad_json = tmp_path / "quadrants.json"
    classified_df, payload = classify_structure_function_quadrants(
        df_stands,
        structure_col="mean_cr_zscore",
        function_col="delta_ndmi",
        structure_threshold=0.0,
        function_threshold=0.0,
        output_json_path=quad_json,
    )
    assert quad_json.exists()
    q_list = classified_df["screening_quadrant"].tolist()
    assert q_list == [
        "Q1_Structurally_Buffered_Resilient",
        "Q2_Acute_Canopy_Moisture_Loss",
        "Q3_Chronic_Structural_Deficit",
        "Q4_Compound_Structural_Spectral_Dieback",
    ]
    assert payload["n_classified_stands"] == 4
    assert payload["quadrant_summary"]["Q4_Compound_Structural_Spectral_Dieback"]["n_stands"] == 1


def test_macro_robust_cwd_climatology_excludes_extremes() -> None:
    import pandas as pd

    from src.macro.generate_drought_labels import (
        assign_anomaly_zscore_labels,
        compute_robust_cwd_climatology,
    )

    rng = np.random.default_rng(42)
    normal_years = 100.0 + rng.normal(0.0, 8.0, size=(10, 3))
    extreme_spike = np.full((1, 3), 500.0)
    cwd_matrix = np.vstack([normal_years, extreme_spike])

    naive_mu = np.mean(cwd_matrix, axis=0)
    robust_mu, robust_sigma = compute_robust_cwd_climatology(cwd_matrix, outlier_z_threshold=1.5)
    assert np.all(np.abs(robust_mu - 100.0) < 10.0)
    assert np.all(naive_mu - robust_mu > 25.0)
    assert np.all(robust_sigma < 20.0)

    df_z = pd.DataFrame(
        {"z_cwd_t": np.concatenate([np.full(40, 2.0), np.full(40, 0.2), np.full(10, 1.25)])}
    )
    labeled = assign_anomaly_zscore_labels(
        df_z, z_col="z_cwd_t", stressed_z_min=1.5, resilient_z_max=1.0
    )
    assert set(labeled["target"].unique()) == {0, 1}
    assert len(labeled) == 80
