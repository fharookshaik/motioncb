"""Environment smoke tests: confirm the GPU stack works before any project code runs."""

import torch


def test_cuda_is_available() -> None:
    assert torch.cuda.is_available(), "CUDA is not available to PyTorch"


def test_gpu_is_rtx_2000_ada() -> None:
    name = torch.cuda.get_device_name(0)
    assert "2000 Ada" in name, f"Unexpected GPU: {name}"
