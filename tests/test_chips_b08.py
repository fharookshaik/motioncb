"""Tests for the B08 chip generator on a small synthetic composite (no real data needed)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.windows import Window

from src.data.chips import stretch_to_uint8
from src.data.chips_b08 import build_b08_chips, chip_path, compare_chips, sample_stems

TILE = "31TEST"
SIZE = 32


def _make_composite(directory: Path) -> Path:
    """A 128 x 128 uint16 band with a repeating ramp, a zero block, and a full-scale block."""
    rows = cols = 128
    dn = (np.arange(rows * cols, dtype=np.int64) * 37 % 10_001).reshape(rows, cols).astype(np.uint16)
    dn[:8, :8] = 0
    dn[100:, 100:] = 9_000
    path = directory / f"{TILE}_2024_summer.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype="uint16",
        count=1,
        height=rows,
        width=cols,
        crs=CRS.from_epsg(32631),
        transform=from_origin(600_000.0, 5_700_000.0, 10.0, 10.0),
        nodata=0,
    ) as dst:
        dst.write(dn, 1)
    return path


def _index(offsets: list[tuple[int, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "chip_id": [f"{TILE}_positive_{n:05d}" for n in range(len(offsets))],
            "tile": TILE,
            "col_off": [c for c, _ in offsets],
            "row_off": [r for _, r in offsets],
            "keep": True,
        }
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_chip_values_match_stretch_of_its_window(tmp_path: Path) -> None:
    composites = tmp_path / "composites"
    composites.mkdir()
    composite = _make_composite(composites)
    index = _index([(0, 0), (50, 60)])
    out = tmp_path / "out"

    stats = build_b08_chips(index, composites, out, 0.5, size_px=SIZE)

    assert stats == {"written": 2, "skipped": 0}
    with rasterio.open(composite) as src:
        for (col, row), chip_id in zip([(0, 0), (50, 60)], index["chip_id"]):
            expected = stretch_to_uint8(src.read(1, window=Window(col, row, SIZE, SIZE)), 0.5)
            with rasterio.open(chip_path(out, TILE, chip_id)) as dst:
                assert dst.count == 1
                assert dst.dtypes[0] == "uint8"
                assert (dst.width, dst.height) == (SIZE, SIZE)
                np.testing.assert_array_equal(dst.read(1), expected)


def test_chip_transform_is_the_window_transform(tmp_path: Path) -> None:
    composites = tmp_path / "composites"
    composites.mkdir()
    composite = _make_composite(composites)
    index = _index([(50, 60)])
    out = tmp_path / "out"
    build_b08_chips(index, composites, out, 0.5, size_px=SIZE)

    with rasterio.open(composite) as src:
        expected = src.window_transform(Window(50, 60, SIZE, SIZE))
    with rasterio.open(chip_path(out, TILE, index["chip_id"][0])) as dst:
        assert dst.crs == src.crs
        assert tuple(dst.transform)[:6] == tuple(expected)[:6]


def test_stretch_endpoints_and_nodata(tmp_path: Path) -> None:
    composites = tmp_path / "composites"
    composites.mkdir()
    _make_composite(composites)
    out = tmp_path / "out"
    # Window at (96, 96) ends at pixel 127. Its bottom-right 4 x 4 pixels are 9,000 DN (0.9 reflectance) -> 255.
    build_b08_chips(_index([(96, 96)]), composites, out, 0.5, size_px=SIZE)
    with rasterio.open(chip_path(out, TILE, f"{TILE}_positive_00000")) as dst:
        assert (dst.read(1)[SIZE - 4:, SIZE - 4:] == 255).all()
    # Window at (0, 0) starts with an 8 x 8 block of zero DN, which must stay nodata (0).
    build_b08_chips(_index([(0, 0)]), composites, out, 0.5, size_px=SIZE, overwrite=True)
    with rasterio.open(chip_path(out, TILE, f"{TILE}_positive_00000")) as dst:
        assert (dst.read(1)[:8, :8] == 0).all()
        assert dst.nodata == 0


def test_build_is_deterministic(tmp_path: Path) -> None:
    composites = tmp_path / "composites"
    composites.mkdir()
    _make_composite(composites)
    index = _index([(0, 0), (50, 60)])
    first, second = tmp_path / "first", tmp_path / "second"
    build_b08_chips(index, composites, first, 0.55, size_px=SIZE)
    build_b08_chips(index, composites, second, 0.55, size_px=SIZE)
    for chip_id in index["chip_id"]:
        assert _sha(chip_path(first, TILE, chip_id)) == _sha(chip_path(second, TILE, chip_id))


def test_resume_skips_existing_and_leaves_no_partial_files(tmp_path: Path) -> None:
    composites = tmp_path / "composites"
    composites.mkdir()
    _make_composite(composites)
    index = _index([(0, 0), (50, 60)])
    out = tmp_path / "out"
    build_b08_chips(index, composites, out, 0.5, size_px=SIZE)
    again = build_b08_chips(index, composites, out, 0.5, size_px=SIZE)
    assert again == {"written": 0, "skipped": 2}
    assert not list(out.rglob("*.part"))


def test_compare_identical_folders_gives_zero_difference(tmp_path: Path) -> None:
    composites = tmp_path / "composites"
    composites.mkdir()
    _make_composite(composites)
    index = _index([(0, 0), (50, 60)])
    out = tmp_path / "out"
    build_b08_chips(index, composites, out, 0.5, size_px=SIZE)
    stems = sample_stems(index, 2)
    result = compare_chips(out, out, stems)
    assert result["mean_abs_diff"] == 0.0
    assert result["stems_with_diff_ge_2"] == 0


def test_sample_stems_is_deterministic() -> None:
    index = pd.DataFrame({"tile": ["A"] * 50, "chip_id": [f"A_{n}" for n in range(50)]})
    assert sample_stems(index, 10) == sample_stems(index, 10)
    assert len(sample_stems(index, 10)) == 10
