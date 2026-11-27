"""B08 (near-infrared) chips, regenerated from the B08 composites.

The B08 chip for a kept RGB chip has the same stem, the same 512 px window (col_off, row_off, size_px from
chips_index.parquet), and the same grid as the RGB chip. Pixels are stretched with the same linear function as
the RGB chips (chips.stretch_to_uint8), using chips.stretch_max_reflectance_b08 from the config. The output is a
single-band uint8 GeoTIFF, nodata 0.

The process is deterministic: no random numbers, and the same inputs give the same bytes.

Examples:
    uv run python -m src.data.chips_b08 build --out data/chips_b08_regen --stretch 0.50
    uv run python -m src.data.chips_b08 compare --existing data/chips_b08 --regen data/chips_b08_regen --n 200
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.chips import stretch_to_uint8

CHIP_SIZE_PX = 512
DEFAULT_STRETCH = 0.55  # chips.stretch_max_reflectance_b08; the first set used 0.50 (see data_checks.md)
COMPARE_SEED = 42


def composite_path(composites_dir: Path, tile: str) -> Path:
    return composites_dir / f"{tile}_2024_summer.tif"


def chip_path(out_dir: Path, tile: str, chip_id: str) -> Path:
    return out_dir / tile / f"{chip_id}.tif"


def write_chip(path: Path, data: np.ndarray, transform, crs) -> None:
    """Write one band of uint8 with nodata 0. Writes to a temporary name first so a stopped run leaves no partial chip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with rasterio.open(
        tmp,
        "w",
        driver="GTiff",
        dtype="uint8",
        count=1,
        height=data.shape[0],
        width=data.shape[1],
        crs=crs,
        transform=transform,
        nodata=0,
        compress="deflate",
    ) as dst:
        dst.write(data, 1)
    os.replace(tmp, path)


def build_b08_chips(
    index: pd.DataFrame,
    composites_dir: Path,
    out_dir: Path,
    stretch_max_reflectance: float,
    size_px: int = CHIP_SIZE_PX,
    tiles: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, int]:
    """Write one B08 chip per row of ``index``. Existing chips are skipped unless ``overwrite`` is set.

    Args:
        index: rows with chip_id, tile, col_off, row_off (the kept rows of chips_index.parquet).
        composites_dir: folder with <tile>_2024_summer.tif, one band of uint16 reflectance x 10,000.
        out_dir: output root. Chips go to out_dir/<tile>/<chip_id>.tif.
        stretch_max_reflectance: reflectance mapped to 255.
        size_px: chip size in pixels.
        tiles: optional list of tile codes to restrict the build to.
        overwrite: rewrite chips that already exist.

    Returns:
        Counts of written and skipped chips.
    """
    written = skipped = 0
    rows = index if tiles is None else index[index["tile"].isin(tiles)]
    for tile, group in rows.groupby("tile", sort=True):
        composite = composite_path(composites_dir, str(tile))
        with rasterio.open(composite) as src:
            for chip_id, col, row in zip(group["chip_id"], group["col_off"], group["row_off"]):
                target = chip_path(out_dir, str(tile), str(chip_id))
                if target.exists() and not overwrite:
                    skipped += 1
                    continue
                window = Window(int(col), int(row), size_px, size_px)
                dn = src.read(1, window=window)
                rgb8 = stretch_to_uint8(dn, stretch_max_reflectance)
                write_chip(target, rgb8, src.window_transform(window), src.crs)
                written += 1
    return {"written": written, "skipped": skipped}


def compare_chips(existing_dir: Path, regen_dir: Path, stems: list[tuple[str, str]]) -> dict[str, float]:
    """Mean absolute grey-level difference between existing and regenerated chips, per stem."""
    diffs = []
    for tile, stem in stems:
        with rasterio.open(chip_path(existing_dir, tile, stem)) as a, rasterio.open(chip_path(regen_dir, tile, stem)) as b:
            diffs.append(float(np.mean(np.abs(a.read(1).astype(np.int16) - b.read(1).astype(np.int16)))))
    arr = np.asarray(diffs)
    return {
        "stems": int(arr.size),
        "mean_abs_diff": float(arr.mean()),
        "median_abs_diff": float(np.median(arr)),
        "max_stem_mean_abs_diff": float(arr.max()),
        "stems_with_diff_ge_2": int((arr >= 2).sum()),
    }


def sample_stems(index: pd.DataFrame, n: int, seed: int = COMPARE_SEED) -> list[tuple[str, str]]:
    picked = index.sample(n=min(n, len(index)), random_state=seed)
    return list(zip(picked["tile"].astype(str), picked["chip_id"].astype(str)))


def _kept_index(index_path: Path) -> pd.DataFrame:
    index = pd.read_parquet(index_path)
    return index[index["keep"]].reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="regenerate the B08 chips")
    build.add_argument("--index", type=Path, default=REPO_ROOT / "data" / "chips" / "chips_index.parquet")
    build.add_argument("--composites", type=Path, default=REPO_ROOT / "data" / "composites_b08")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--stretch", type=float, default=DEFAULT_STRETCH)
    build.add_argument("--tiles", nargs="*", default=None)
    build.add_argument("--overwrite", action="store_true")

    compare = sub.add_parser("compare", help="compare regenerated chips with existing ones on a sample")
    compare.add_argument("--index", type=Path, default=REPO_ROOT / "data" / "chips" / "chips_index.parquet")
    compare.add_argument("--existing", type=Path, default=REPO_ROOT / "data" / "chips_b08")
    compare.add_argument("--regen", type=Path, required=True)
    compare.add_argument("--n", type=int, default=200)

    args = parser.parse_args(argv)
    kept = _kept_index(args.index)
    if args.command == "build":
        stats = build_b08_chips(kept, args.composites, args.out, args.stretch, tiles=args.tiles,
                                overwrite=args.overwrite)
        print(f"build: {stats}", flush=True)
    else:
        result = compare_chips(args.existing, args.regen, sample_stems(kept, args.n))
        print(f"compare: {result}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
