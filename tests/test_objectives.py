"""The training losses (needs torch, no weights and no GPU):  pytest tests"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from barbet_speech.training.objectives import masked_mse  # noqa: E402


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('frames', [100, 2047, 2048, 6000])
def test_masked_mse_with_many_frames(dtype, frames):
    """2,048 frames x 32 dimensions do not fit into a float16 count"""
    torch.manual_seed(0)
    full = torch.randn(1, frames, 32)
    prediction = full.to(dtype).requires_grad_()
    loss = masked_mse(prediction, torch.zeros(1, frames, 32, dtype=dtype), torch.ones(1, frames, dtype=torch.bool))
    loss.backward()
    assert loss.item() == pytest.approx(full.square().mean().item(), rel=.01)
    assert prediction.grad.float().abs().sum() > 0


def test_masked_mse_ignores_padding():
    prediction = torch.ones(2, 4, 3); target = torch.zeros(2, 4, 3)
    target[1, 2:] = float('nan')
    mask = torch.tensor([[True] * 4, [True, True, False, False]])
    assert masked_mse(prediction, target, mask).item() == 1.0
