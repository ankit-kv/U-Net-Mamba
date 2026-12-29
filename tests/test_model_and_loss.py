import torch
import pytest

from unet_mamba.losses import SegmentationLoss
from unet_mamba.models import build_model


def test_unet_returns_logits_and_backward_works():
    cfg = {
        "name": "unet_mamba", "input_channels": 3, "num_classes": 1,
        "base_channels": 8, "dropout": 0.0,
    }
    if not torch.cuda.is_available():
        pytest.skip("Mamba requires CUDA")
    model = build_model(cfg).cuda()
    image = torch.randn(2, 3, 64, 64).cuda()
    target = torch.randint(0, 2, (2, 1, 64, 64)).float().cuda()
    logits = model(image)
    assert logits.shape == target.shape
    # Raw logits are not restricted to [0, 1]. Loss applies sigmoid exactly once.
    loss = SegmentationLoss({"name": "combined"})(logits, target)
    loss.backward()
    assert torch.isfinite(loss)


