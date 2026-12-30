"""Device-handling coverage for the Mega53 forward path used by vocal refinement."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from app.engines.mega_roformer import VOCAL_HEADS, MaskEstimator, MegaRoformer

from .test_roformer_worker import _fake_istft

_TINY = {
    "dim": 8,
    "heads": 2,
    "dim_head": 4,
    "depth": 1,
    "stft_n_fft": 16,
    "stft_hop_length": 8,
    "stft_win_length": 16,
    "stft_normalized": True,
    "freqs_per_bands": [4, 5],
    "mlp_expansion_factor": 2,
}


def _tiny_options() -> dict[str, object]:
    return dict(_TINY, num_stems=len(VOCAL_HEADS))


def _cpu_mask_estimators() -> nn.ModuleList:
    # MegaRoformer builds native head estimators lazily (on the meta device) before the
    # checkpoint load prunes them; a real forward pass needs the materialized versions.
    band_dims = tuple(4 * size for size in _TINY["freqs_per_bands"])
    return nn.ModuleList(
        MaskEstimator(_TINY["dim"], band_dims, _TINY["mlp_expansion_factor"])
        for _ in VOCAL_HEADS
    )


def test_mega_roformer_forward_uses_parameter_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("torch.istft", _fake_istft)
    model = MegaRoformer(_tiny_options())
    model.mask_estimators = _cpu_mask_estimators()
    # meta is a real non-CPU torch device, so this exercises the mismatch without a GPU.
    model.to("meta")
    raw_audio = torch.zeros(1, 2, 96)
    assert raw_audio.device.type == "cpu"

    estimate = model(raw_audio)

    assert estimate.device == model.device == torch.device("meta")
    assert tuple(estimate.shape) == (1, len(VOCAL_HEADS), 2, 96)


def test_mega_roformer_forward_keeps_cpu_run_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("torch.istft", _fake_istft)
    model = MegaRoformer(_tiny_options())
    model.mask_estimators = _cpu_mask_estimators()

    estimate = model(torch.zeros(1, 2, 64))

    assert estimate.device.type == "cpu"
    assert tuple(estimate.shape) == (1, len(VOCAL_HEADS), 2, 64)
