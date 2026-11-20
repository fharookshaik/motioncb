"""Sentinel-2 L2A access through Microsoft Planetary Computer (STAC).

Sentinel-2 L2A stores reflectance as integers scaled by 10,000. From processing
baseline 04.00 onward, ESA adds an offset of -1000 to the stored values. This module
applies that offset per scene, so the output is reflectance from 0 to about 1.

Run the demo to write a preview of one scene over a known solar park:
    uv run python -m src.data.stac
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import planetary_computer
import pystac
import pystac_client
import xarray as xr

PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
RGB_BANDS = ("B04", "B03", "B02")  # red, green, blue
SCALE = 1.0 / 10_000.0
BASELINE_OFFSET_THRESHOLD = 4.0
BASELINE_OFFSET = -1000


def open_catalog() -> pystac_client.Client:
    """Open the Planetary Computer STAC API. Asset URLs are signed automatically."""
    return pystac_client.Client.open(PC_STAC_URL, modifier=planetary_computer.sign_inplace)


def reflectance_offset(item: pystac.Item) -> int:
    """Return the DN offset for one scene from its processing baseline (e.g. '05.11')."""
    baseline = item.properties.get("s2:processing_baseline")
    if baseline is None:
        raise ValueError(f"Scene {item.id} has no s2:processing_baseline; cannot set offset")
    return BASELINE_OFFSET if float(baseline) >= BASELINE_OFFSET_THRESHOLD else 0


def sort_by_cloud_cover(items: Sequence[pystac.Item]) -> list[pystac.Item]:
    """Sort scenes from least to most cloudy (eo:cloud_cover)."""
    return sorted(items, key=lambda item: float(item.properties.get("eo:cloud_cover", 100.0)))


def search_scenes(
    catalog: pystac_client.Client,
    bbox_wgs84: tuple[float, float, float, float],
    start: str,
    end: str,
    max_cloud_pct: float = 20.0,
    max_items: int = 200,
) -> list[pystac.Item]:
    """Search for Sentinel-2 L2A scenes that overlap bbox between start and end (YYYY-MM-DD)."""
    search = catalog.search(
        collections=[COLLECTION],
        bbox=list(bbox_wgs84),
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud_pct}},
        max_items=max_items,
    )
    return sort_by_cloud_cover(list(search.items()))


def load_rgb(
    items: Sequence[pystac.Item],
    bbox_wgs84: tuple[float, float, float, float],
    resolution: float = 10.0,
) -> xr.DataArray:
    """Load red, green, blue reflectance for the scenes, on one grid.

    Returns a DataArray with dims (time, band, y, x), band = ['B04', 'B03', 'B02'],
    and float reflectance after the per-scene offset and scale are applied.
    """
    import odc.stac

    ordered = sorted(items, key=lambda item: item.datetime)
    ds = odc.stac.load(
        ordered,
        bands=list(RGB_BANDS),
        bbox=bbox_wgs84,
        resolution=resolution,
        groupby="time",
    )
    if ds.sizes["time"] != len(ordered):
        raise RuntimeError(
            f"Loaded {ds.sizes['time']} time steps for {len(ordered)} scenes. "
            "Scenes with identical timestamps cannot be matched to offsets."
        )
    cube = ds.to_array(dim="band").transpose("time", "band", "y", "x")
    offsets = np.array([reflectance_offset(item) for item in ordered], dtype=np.float32)
    values = (cube.astype("float32") + offsets[:, None, None, None]) * SCALE
    return values.clip(0.0, 1.0)


def rgb_preview(reflectance: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    """Stretch a (3, y, x) reflectance array to uint8 (y, x, 3) for display.

    The percentile limits are computed over all three bands together, so colours stay
    balanced.
    """
    if reflectance.ndim != 3 or reflectance.shape[0] != 3:
        raise ValueError(f"Expected shape (3, y, x), got {reflectance.shape}")
    valid = reflectance[np.isfinite(reflectance)]
    low, high = np.percentile(valid, [low_pct, high_pct])
    scaled = (reflectance - low) / max(high - low, 1e-6)
    rgb = np.clip(scaled, 0.0, 1.0).transpose(1, 2, 0)
    return (rgb * 255).astype(np.uint8)


def write_demo_preview(out_path: Path) -> None:
    """Save one cloud-screened scene over the largest val-split solar park, with its outline."""
    import geopandas as gpd
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    processed = Path("data/processed")
    polygons = gpd.read_file(processed / "gmpv_positives.gpkg", layer="polygons")
    splits = pd.read_parquet(processed / "gmpv_splits.parquet")
    target = polygons.merge(splits[["area_id", "split"]], on="area_id")
    target = target[target["split"] == "val"].sort_values("area_ha", ascending=False).iloc[0:1]
    centre = target.geometry.centroid.to_crs("EPSG:4326").iloc[0]
    half = 0.02  # degrees, about 1.5 km
    bbox = (centre.x - half, centre.y - half, centre.x + half, centre.y + half)

    catalog = open_catalog()
    items = search_scenes(catalog, bbox, "2024-06-01", "2024-08-31", max_cloud_pct=20.0)
    if not items:
        raise RuntimeError("No Sentinel-2 scenes found for the demo window.")
    scene = items[0]
    print(f"Scene: {scene.id}  cloud={scene.properties['eo:cloud_cover']:.1f}%  "
          f"baseline={scene.properties['s2:processing_baseline']}  offset={reflectance_offset(scene)}")

    cube = load_rgb([scene], bbox)
    image = cube.isel(time=0).values  # (band, y, x)
    preview = rgb_preview(image)
    print(f"Loaded {image.shape} reflectance, min={np.nanmin(image):.3f} max={np.nanmax(image):.3f}, "
          f"CRS={cube.odc.crs}")

    ds_crs = cube.odc.crs.to_epsg()
    outline = target.to_crs(ds_crs).geometry.iloc[0]
    x, y = cube.x.values, cube.y.values
    extent = [x.min(), x.max(), y.min(), y.max()]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(preview, extent=extent, origin="upper")
    for geom in getattr(outline, "geoms", [outline]):
        xs, ys = geom.exterior.xy
        ax.plot(xs, ys, color="yellow", linewidth=1.2)
    ax.set_title(f"{scene.id}\nyellow = ground truth polygon, {target['area_ha'].iloc[0]:.1f} ha")
    ax.set_xlabel(f"EPSG:{ds_crs} easting (m)")
    ax.set_ylabel(f"EPSG:{ds_crs} northing (m)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    write_demo_preview(Path("data/processed/previews/scene_check.png"))
