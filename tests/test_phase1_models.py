"""Phase 1 adapters (output shape, common interface) and semantic mask rasterization."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.semantic_masks import mask_from_label_file, mask_from_polygons
from src.models.adapters import ARCHITECTURES, build_model


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_every_architecture_returns_one_channel_at_input_size(name: str) -> None:
    torch.manual_seed(0)
    model = build_model(name, pretrained=False).eval()
    x = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        out = model(x)
    assert tuple(out.shape) == (2, 1, 128, 128)


def test_segformer_b1_is_larger_than_b0() -> None:
    b0 = sum(p.numel() for p in build_model("segformer_b0", pretrained=False).parameters())
    b1 = sum(p.numel() for p in build_model("segformer_b1", pretrained=False).parameters())
    assert b1 > b0


def test_unknown_architecture_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model("resnet50", pretrained=False)


def test_square_polygon_mask_area_matches_polygon_area() -> None:
    square = np.array([[10.0, 10.0], [110.0, 10.0], [110.0, 110.0], [10.0, 110.0]])  # 100 x 100 px
    mask = mask_from_polygons([square], size=256)
    assert mask.dtype == np.uint8
    assert abs(int(mask.sum()) - 10_000) / 10_000 < 0.03


def test_overlapping_polygons_are_not_double_counted() -> None:
    a = np.array([[10.0, 10.0], [60.0, 10.0], [60.0, 60.0], [10.0, 60.0]])
    b = np.array([[30.0, 30.0], [80.0, 30.0], [80.0, 80.0], [30.0, 80.0]])
    union = int(mask_from_polygons([a, b], size=128).sum())
    single_a = int(mask_from_polygons([a], size=128).sum())
    single_b = int(mask_from_polygons([b], size=128).sum())
    assert union < single_a + single_b
    assert union > max(single_a, single_b)


def test_empty_label_file_gives_all_zero_mask(tmp_path: Path) -> None:
    label = tmp_path / "chip.txt"
    label.write_text("", encoding="utf-8")
    assert int(mask_from_label_file(label, size=64).sum()) == 0

def test_probability_components_become_offset_polygons() -> None:
    from src.models.semantic_train import probability_to_polygons

    prob = np.zeros((128, 128), dtype=np.float32)
    prob[10:40, 20:50] = 0.9  # 30 x 30 block
    prob[90:92, 90:92] = 0.9  # 4-pixel fragment, dropped by min_pixels
    polygons = probability_to_polygons(prob, threshold=0.5, min_pixels=10)
    assert len(polygons) == 1
    xs, ys = polygons[0][:, 0], polygons[0][:, 1]
    assert 19 <= xs.min() <= 21 and 48 <= xs.max() <= 50
    assert 9 <= ys.min() <= 11 and 38 <= ys.max() <= 40
