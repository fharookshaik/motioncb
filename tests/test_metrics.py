"""Object and pixel metrics on synthetic masks."""

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

from src.utils.metrics import (
    Counts,
    pixel_counts,
    pixel_scores,
    rasterize,
    score_chip,
    size_bin,
)

SIZE = 64


def _square(x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    return rasterize(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), SIZE)


def _polygon_mask(poly) -> np.ndarray:  # type: ignore[no-untyped-def]
    return rasterize(np.asarray(poly.exterior.coords)[:-1], SIZE)


def test_ground_truth_scored_against_itself_gives_f1_one() -> None:
    gt = [_square(2, 2, 12, 12), _square(30, 30, 40, 45)]
    counts = score_chip(gt, gt, iou_threshold=0.5)
    assert (counts.tp, counts.fp, counts.fn) == (2, 0, 0)
    assert counts.f1 == 1.0


def test_no_overlap_gives_f1_zero() -> None:
    gt = [_square(2, 2, 12, 12)]
    pred = [_square(40, 40, 50, 50)]
    counts = score_chip(gt, pred, iou_threshold=0.5)
    assert (counts.tp, counts.fp, counts.fn) == (0, 1, 1)
    assert counts.f1 == 0.0


def test_one_prediction_covering_two_objects_is_one_match_and_one_fn() -> None:
    big = box(10, 10, 20, 20)     # 100 px
    small = box(30, 10, 32, 20)   # 20 px
    bridge = box(20, 14, 30, 16)  # joins them, adds 20 px to the prediction
    gt = [_square(10, 10, 20, 20), _square(30, 10, 32, 20)]
    pred = [_polygon_mask(unary_union([big, small, bridge]))]
    counts = score_chip(gt, pred, iou_threshold=0.5)
    assert (counts.tp, counts.fp, counts.fn) == (1, 0, 1)


def test_duplicate_prediction_is_false_positive() -> None:
    gt = [_square(10, 10, 30, 30)]
    pred = [_square(10, 10, 30, 30), _square(10, 10, 30, 30)]
    counts = score_chip(gt, pred, iou_threshold=0.5)
    assert (counts.tp, counts.fp, counts.fn) == (1, 1, 0)


def test_greedy_and_hungarian_agree_on_simple_case() -> None:
    gt = [_square(2, 2, 12, 12), _square(30, 30, 40, 40)]
    pred = [_square(3, 3, 13, 13), _square(31, 31, 41, 41)]
    h = score_chip(gt, pred, 0.5, method="hungarian")
    g = score_chip(gt, pred, 0.5, method="greedy")
    assert (h.tp, h.fp, h.fn) == (g.tp, g.fp, g.fn) == (2, 0, 0)


def test_size_bins_follow_hectare_thresholds() -> None:
    assert size_bin(0.5) == "small"
    assert size_bin(1.0) == "medium"
    assert size_bin(4.99) == "medium"
    assert size_bin(5.0) == "large"


def test_size_bin_counts_use_ground_truth_area_for_tp_and_fn() -> None:
    gt = [_square(2, 2, 12, 12)]  # 100 px = 1 ha exactly -> medium
    counts = score_chip(gt, [], iou_threshold=0.5)
    assert counts.by_bin["medium"]["fn"] == 1
    assert counts.fn == 1


def test_pixel_scores_from_summed_counts() -> None:
    gt = np.zeros((SIZE, SIZE), bool)
    gt[0:10, 0:10] = True
    pred = np.zeros_like(gt)
    pred[0:10, 0:5] = True
    c = pixel_counts(gt, pred)
    scores = pixel_scores(c["tp"], c["fp"], c["fn"])
    assert scores["iou"] == 50 / 100
    assert scores["precision"] == 1.0
    assert scores["recall"] == 0.5


def test_counts_add_across_chips() -> None:
    a = Counts(tp=1, fp=0, fn=1)
    b = Counts(tp=0, fp=2, fn=0)
    a.add(b)
    assert (a.tp, a.fp, a.fn) == (1, 2, 1)
    assert a.precision == 1 / 3
