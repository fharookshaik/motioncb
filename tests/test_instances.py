"""Instance extraction on synthetic probability maps (threshold and watershed)."""

from __future__ import annotations

import numpy as np

from src.models.instances import threshold_polygons, watershed_polygons
from src.models.semantic_train import probability_to_polygons

SIZE = 256


def _two_touching_discs() -> np.ndarray:
    """Two discs of radius 40 px, 60 px apart. The mask is one connected component with a neck."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    left = (xx - 100) ** 2 + (yy - 128) ** 2 <= 40**2
    right = (xx - 160) ** 2 + (yy - 128) ** 2 <= 40**2
    return (left | right).astype(np.float32)


def _single_disc() -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    return (((xx - 128) ** 2 + (yy - 128) ** 2) <= 30**2).astype(np.float32)


def test_threshold_polygons_matches_phase1_instance_step() -> None:
    prob = _two_touching_discs()
    assert len(threshold_polygons(prob, 0.5, 10)) == len(probability_to_polygons(prob, 0.5, 10)) == 1


def test_watershed_splits_touching_discs_into_two() -> None:
    polygons = watershed_polygons(_two_touching_discs(), threshold=0.5, min_distance=5, h_fraction=0.3, min_pixels=10)
    assert len(polygons) == 2
    centres = sorted(float(p[:, 0].mean()) for p in polygons)
    assert centres[0] < 130 < centres[1]


def test_watershed_keeps_single_blob_as_one() -> None:
    polygons = watershed_polygons(_single_disc(), threshold=0.5, min_distance=5, h_fraction=0.3, min_pixels=10)
    assert len(polygons) == 1


def test_watershed_drops_small_regions() -> None:
    prob = np.zeros((SIZE, SIZE), dtype=np.float32)
    prob[10:13, 10:13] = 1.0  # 9 pixels
    assert watershed_polygons(prob, threshold=0.5, min_distance=5, h_fraction=0.3, min_pixels=10) == []
    assert len(watershed_polygons(prob, threshold=0.5, min_distance=5, h_fraction=0.3, min_pixels=5)) == 1


def test_h_fraction_controls_whether_a_small_peak_becomes_an_instance() -> None:
    # Large disc (radius 40) and small disc (radius 15), centres 50 px apart, so they overlap.
    # The small disc peaks at about 15 px. With h = 0.5 the threshold is 20 px, so it is suppressed.
    # With h = 0.3 the threshold is 12 px, so it is kept as its own instance.
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    prob = (((xx - 100) ** 2 + (yy - 128) ** 2 <= 40**2) | ((xx - 150) ** 2 + (yy - 128) ** 2 <= 15**2)).astype(np.float32)
    assert len(watershed_polygons(prob, threshold=0.5, min_distance=5, h_fraction=0.5, min_pixels=10)) == 1
    assert len(watershed_polygons(prob, threshold=0.5, min_distance=5, h_fraction=0.3, min_pixels=10)) == 2


def test_empty_map_gives_no_instances() -> None:
    assert watershed_polygons(np.zeros((SIZE, SIZE), dtype=np.float32), 0.5, 5, 0.3, 10) == []
