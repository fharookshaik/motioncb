"""Instance extraction from a semantic probability map (runbook T1.2).

Two methods, both returning polygons in pixel coordinates (outer contours), so they can be scored with
src/models/evaluate.score_dataset:

    threshold_polygons   connected components of prob >= threshold (the Phase 1 instance step)
    watershed_polygons   distance-transform watershed. Peaks of the distance map are markers. A peak counts only
                         when it is the highest value within min_distance pixels and reaches h_fraction of the
                         highest distance in its component. Each marker grows into its basin of the watershed.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

from src.models.semantic_train import probability_to_polygons


def threshold_polygons(prob: np.ndarray, threshold: float, min_pixels: int) -> list[np.ndarray]:
    """Connected-component instances (Phase 1 instance step)."""
    return probability_to_polygons(prob, threshold, min_pixels)


def _region_polygons(labels: np.ndarray, min_pixels: int) -> list[np.ndarray]:
    """Outer polygon of each labelled region with at least min_pixels pixels."""
    polygons: list[np.ndarray] = []
    for region, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        crop = (labels[box] == region).astype(np.uint8)
        if int(crop.sum()) < min_pixels:
            continue
        contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        outer = max(contours, key=cv2.contourArea)
        if len(outer) >= 3:
            offset = np.array([box[1].start, box[0].start], dtype=float)
            polygons.append(outer.reshape(-1, 2).astype(float) + offset)
    return polygons


def watershed_polygons(
    prob: np.ndarray,
    threshold: float,
    min_distance: int,
    h_fraction: float,
    min_pixels: int,
) -> list[np.ndarray]:
    """Instances from a distance-transform watershed of the thresholded mask.

    Args:
        prob: probability map (H x W).
        threshold: foreground threshold on prob.
        min_distance: a peak must be the maximum of its (2 x min_distance + 1) window.
        h_fraction: a peak must reach this fraction of the highest distance in its connected component.
        min_pixels: regions smaller than this are dropped.
    """
    binary = prob >= threshold
    if not binary.any():
        return []
    distance = ndimage.distance_transform_edt(binary).astype(np.float32)
    components, count = ndimage.label(binary, structure=np.ones((3, 3), dtype=int))
    component_max = np.zeros(count + 1, dtype=np.float32)
    component_max[1:] = ndimage.maximum(distance, components, index=np.arange(1, count + 1))

    window = 2 * int(min_distance) + 1
    local_max = (distance == ndimage.maximum_filter(distance, size=window)) & binary & (distance > 0)
    peaks = local_max & (distance >= h_fraction * component_max[components])

    # Every component needs one marker, or its pixels stay unlabelled. Use its highest pixel when no peak passed.
    has_marker = np.zeros(count + 1, dtype=bool)
    has_marker[np.unique(components[peaks])] = True
    for component in np.flatnonzero(~has_marker[1:]) + 1:
        region = np.where(components == component, distance, -1.0)
        y, x = np.unravel_index(int(np.argmax(region)), region.shape)
        peaks[y, x] = True

    markers, _ = ndimage.label(peaks, structure=np.ones((3, 3), dtype=int))
    labels = watershed(-distance, markers=markers, mask=binary)
    return _region_polygons(labels, min_pixels)
