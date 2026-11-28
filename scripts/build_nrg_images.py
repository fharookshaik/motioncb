"""Build the NRG false-colour dataset from the verified B08 chips and the Phase 1 RGB PNGs (runbook T2.2).

Channel order of an NRG image (PNG, RGB order):
    R = B08 (near infrared, data/chips_b08)
    G = B04 (red), the first channel of the Phase 1 RGB PNG
    B = B03 (green), the second channel of the Phase 1 RGB PNG

Output (read by run_experiment.py with paths.source=data/yolo_nrg):
    data/yolo_nrg/images/<split>/<chip>.png      NRG images, same split folders as data/yolo_p1
    data/yolo_nrg/labels/<split>/<chip>.txt      hard links to the Phase 1 labels (same content)

Resumes: existing outputs are skipped. Run detached (about 17,800 chips):
    uv run python scripts/build_nrg_images.py
    uv run python scripts/build_nrg_images.py --check   (writes experiments/summary/nrg_check.png, 10 chips)
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
RGB_ROOT = REPO / "data" / "yolo_p1"
B08_ROOT = REPO / "data" / "chips_b08"
OUT_ROOT = REPO / "data" / "yolo_nrg"
SPLITS = ("train", "val", "test")


def nrg_from(rgb: np.ndarray, b08: np.ndarray) -> np.ndarray:
    """Stack B08, red and green into an RGB-order image."""
    return np.stack([b08, rgb[..., 0], rgb[..., 1]], axis=-1).astype(np.uint8)


def link_or_copy(source: Path, target: Path) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def build(index: pd.DataFrame) -> dict[str, int]:
    tiles = dict(zip(index["chip_id"].astype(str), index["tile"].astype(str)))
    written = skipped = 0
    for split in SPLITS:
        out_images = OUT_ROOT / "images" / split
        out_images.mkdir(parents=True, exist_ok=True)
        for png in sorted((RGB_ROOT / "images" / split).glob("*.png")):
            stem = png.stem
            target = out_images / png.name
            link_or_copy(RGB_ROOT / "labels" / split / f"{stem}.txt", OUT_ROOT / "labels" / split / f"{stem}.txt")
            if target.exists():
                skipped += 1
                continue
            with rasterio.open(B08_ROOT / tiles[stem] / f"{stem}.tif") as src:
                b08 = src.read(1)
            rgb = np.asarray(Image.open(png).convert("RGB"))
            Image.fromarray(nrg_from(rgb, b08), mode="RGB").save(target)
            written += 1
            if written % 2000 == 0:
                print(f"  {split}: {written} written", flush=True)
    return {"written": written, "skipped": skipped}


def check(index: pd.DataFrame) -> None:
    """Visual check: RGB and NRG side by side for 10 random chips, and an exact channel test on 50 chips."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample = index.sample(n=50, random_state=42)
    for chip_id, split in zip(sample["chip_id"].astype(str), sample["split"].astype(str)):
        rgb = np.asarray(Image.open(RGB_ROOT / "images" / split / f"{chip_id}.png").convert("RGB"))
        nrg = np.asarray(Image.open(OUT_ROOT / "images" / split / f"{chip_id}.png").convert("RGB"))
        assert np.array_equal(nrg[..., 1], rgb[..., 0]) and np.array_equal(nrg[..., 2], rgb[..., 1]), chip_id
    print("channel check passed on 50 chips", flush=True)

    ids = sample.head(10)
    fig, axes = plt.subplots(2, 10, figsize=(20, 4.4))
    for col, (chip_id, split) in enumerate(zip(ids["chip_id"].astype(str), ids["split"].astype(str))):
        rgb = Image.open(RGB_ROOT / "images" / split / f"{chip_id}.png")
        nrg = Image.open(OUT_ROOT / "images" / split / f"{chip_id}.png")
        axes[0, col].imshow(rgb)
        axes[1, col].imshow(nrg)
        axes[0, col].set_title(chip_id[-12:], fontsize=7)
        axes[0, col].axis("off")
        axes[1, col].axis("off")
    axes[0, 0].set_ylabel("RGB")
    fig.suptitle("Top: RGB (B04, B03, B02). Bottom: NRG (B08, B04, B03). 10 random chips.")
    out = REPO / "experiments" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "nrg_check.png", dpi=110)
    plt.close(fig)
    print(f"wrote {out / 'nrg_check.png'}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    index = pd.read_parquet(REPO / "data" / "chips" / "chips_index.parquet")
    index = index[index["keep"]].reset_index(drop=True)
    if args.check:
        check(index)
        return 0
    stats = build(index)
    print(f"done: {stats}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
