"""Check the existing B08 (near-infrared) chips against the RGB chip index and the B08 composites.

Checks (task T0.3):
    1. The stems in data/chips_b08 equal the kept RGB chip IDs (chips_index.parquet, keep == True).
    2. Every B08 chip is 1 band, uint8, 512 x 512, EPSG:32631, and has the same transform as the RGB
       chip with the same stem.
    3. Count of all-zero chips, and the fraction of zero pixels over all chips.
    4. On a random sample of 500 chips (seed 42): 1st, 50th and 99th percentile of the B08 reflectance
       read from the composite window, and of the uint8 chip values. Also the stretch that the existing
       chips imply (least-squares fit of uint8 against reflectance) and the stretch a 99th-percentile
       rule would give, rounded to 0.05.

Writes:
    experiments/summary/chips_b08_check.json   all numbers
    experiments/summary/data_checks.md         section "B08 chips" (replaced on each run)

Run detached, it reads about 17,800 files:
    uv run python scripts/check_chips_b08.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

REPO = Path(__file__).resolve().parents[1]

CHIPS_RGB = REPO / "data" / "chips"
CHIPS_B08 = REPO / "data" / "chips_b08"
COMPOSITES_B08 = REPO / "data" / "composites_b08"
SUMMARY = REPO / "experiments" / "summary"
SECTION_START = "<!-- B08 chips start -->"
SECTION_END = "<!-- B08 chips end -->"
SAMPLE_SIZE = 500
SEED = 42


def kept_index() -> pd.DataFrame:
    index = pd.read_parquet(CHIPS_RGB / "chips_index.parquet")
    return index[index["keep"]].reset_index(drop=True)


def rgb_chip_path(tile: str, stem: str) -> Path:
    return CHIPS_RGB / tile / f"{stem}.tif"


def b08_chip_path(tile: str, stem: str) -> Path:
    return CHIPS_B08 / tile / f"{stem}.tif"


def check_stems(kept: pd.DataFrame) -> dict[str, object]:
    found = {p.stem for p in CHIPS_B08.rglob("*.tif")}
    expected = set(kept["chip_id"])
    return {
        "kept_rgb_chips": len(expected),
        "b08_files": len(found),
        "missing_in_b08": len(expected - found),
        "extra_in_b08": len(found - expected),
        "stems_equal": found == expected,
    }


def check_headers_and_content(kept: pd.DataFrame) -> dict[str, object]:
    """Header check against the RGB chip and a full read for zero counts."""
    problems: list[str] = []
    all_zero = 0
    zero_pixels = 0
    total_pixels = 0
    checked = 0
    started = time.time()
    for n, (tile, stem) in enumerate(zip(kept["tile"], kept["chip_id"])):
        b08 = b08_chip_path(tile, stem)
        rgb = rgb_chip_path(tile, stem)
        if not b08.exists():
            continue
        with rasterio.open(b08) as b, rasterio.open(rgb) as r:
            if b.count != 1 or b.dtypes[0] != "uint8":
                problems.append(f"{stem}: count={b.count} dtype={b.dtypes[0]}")
            if (b.width, b.height) != (512, 512):
                problems.append(f"{stem}: size {b.width}x{b.height}")
            if b.crs != r.crs:
                problems.append(f"{stem}: crs {b.crs} != {r.crs}")
            if not np.allclose(tuple(b.transform), tuple(r.transform)):
                problems.append(f"{stem}: transform differs from RGB chip")
            arr = b.read(1)
            zeros = int((arr == 0).sum())
            zero_pixels += zeros
            total_pixels += arr.size
            if zeros == arr.size:
                all_zero += 1
        checked += 1
        if n and n % 2000 == 0:
            print(f"  headers checked: {n} ({time.time() - started:.0f} s)", flush=True)
    return {
        "checked": checked,
        "header_problems": len(problems),
        "first_problems": problems[:10],
        "all_zero_chips": all_zero,
        "zero_pixel_fraction": zero_pixels / max(total_pixels, 1),
    }


def sample_percentiles(kept: pd.DataFrame) -> dict[str, object]:
    sample = kept.sample(n=min(SAMPLE_SIZE, len(kept)), random_state=SEED)
    raw_values: list[np.ndarray] = []
    chip_values: list[np.ndarray] = []
    for tile, group in sample.groupby("tile"):
        composite = COMPOSITES_B08 / f"{tile}_2024_summer.tif"
        with rasterio.open(composite) as src:
            for stem, col, row in zip(group["chip_id"], group["col_off"], group["row_off"]):
                raw = src.read(1, window=Window(int(col), int(row), 512, 512)).astype(np.float32)
                raw_values.append(raw.ravel())
                with rasterio.open(b08_chip_path(tile, stem)) as dst:
                    chip_values.append(dst.read(1).astype(np.float32).ravel())
    refl = np.concatenate(raw_values) / 10_000.0
    chips = np.concatenate(chip_values)

    # Fit uint8 = 255 * refl / s on pixels that are not zero and not saturated.
    usable = (chips > 0) & (chips < 255)
    slope = float(np.sum(chips[usable] * refl[usable]) / np.sum(refl[usable] ** 2))
    implied_stretch = 255.0 / slope if slope > 0 else float("nan")

    p1, p50, p99 = (float(v) for v in np.percentile(refl, [1, 50, 99]))
    c1, c50, c99 = (float(v) for v in np.percentile(chips, [1, 50, 99]))
    rule_stretch = round(p99 / 0.05) * 0.05
    return {
        "sample_chips": len(sample),
        "pixels": int(refl.size),
        "raw_zero_fraction": float(np.mean(refl == 0)),
        "reflectance_p01": p1,
        "reflectance_p50": p50,
        "reflectance_p99": p99,
        "chip_uint8_p01": c1,
        "chip_uint8_p50": c50,
        "chip_uint8_p99": c99,
        "implied_stretch_existing_chips": implied_stretch,
        "stretch_rule_p99_rounded_0.05": round(rule_stretch, 2),
    }


def write_markdown(results: dict[str, object]) -> None:
    stems, content, pct = results["stems"], results["content"], results["percentiles"]
    lines = [
        SECTION_START,
        "## B08 chips (T0.3)",
        "",
        (f"- Stems: {stems['b08_files']} B08 files, {stems['kept_rgb_chips']} kept RGB chips. "
        f"Missing in B08: {stems['missing_in_b08']}. Extra in B08: {stems['extra_in_b08']}. "
        f"Equal sets: {stems['stems_equal']}."),
        (f"- Header check on {content['checked']} chips: {content['header_problems']} problems "
        "(1 band, uint8, 512 x 512, same CRS and transform as the RGB chip)."),
        (f"- All-zero chips: {content['all_zero_chips']}. Zero-pixel fraction: "
        f"{content['zero_pixel_fraction']:.4f}."),
        (f"- Sample of {pct['sample_chips']} chips ({pct['pixels']} pixels, seed {SEED}): "
        f"B08 reflectance 1st / 50th / 99th percentile = {pct['reflectance_p01']:.4f} / "
        f"{pct['reflectance_p50']:.4f} / {pct['reflectance_p99']:.4f}."),
        (f"- uint8 chip values 1st / 50th / 99th percentile = {pct['chip_uint8_p01']:.0f} / "
        f"{pct['chip_uint8_p50']:.0f} / {pct['chip_uint8_p99']:.0f}."),
        (f"- Stretch implied by the existing chips: {pct['implied_stretch_existing_chips']:.3f} reflectance "
        "at uint8 255."),
        f"- Stretch from the 99th-percentile rule (round to 0.05): {pct['stretch_rule_p99_rounded_0.05']:.2f}.",
        SECTION_END,
    ]
    SUMMARY.mkdir(parents=True, exist_ok=True)
    path = SUMMARY / "data_checks.md"
    block = "\n".join(lines) + "\n"
    if path.exists():
        text = path.read_text(encoding="utf-8")
        if SECTION_START in text and SECTION_END in text:
            head = text.split(SECTION_START)[0]
            tail = text.split(SECTION_END, 1)[1]
            text = head + block + tail.lstrip("\n")
        else:
            text = text.rstrip() + "\n\n" + block
    else:
        text = "# Data checks (T0.3)\n\n" + block
    path.write_text(text, encoding="utf-8")


def main() -> int:
    started = time.time()
    kept = kept_index()
    print(f"kept RGB chips: {len(kept)} across {kept['tile'].nunique()} tiles", flush=True)
    stems = check_stems(kept)
    print(f"stems: {stems}", flush=True)
    content = check_headers_and_content(kept)
    print(f"content: {content}", flush=True)
    percentiles = sample_percentiles(kept)
    print(f"percentiles: {percentiles}", flush=True)
    results = {"stems": stems, "content": content, "percentiles": percentiles,
               "minutes": round((time.time() - started) / 60, 2)}
    SUMMARY.mkdir(parents=True, exist_ok=True)
    (SUMMARY / "chips_b08_check.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_markdown(results)
    print(f"done in {results['minutes']} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
