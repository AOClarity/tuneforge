from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import app.engines.roformer_worker as roformer_worker_module
from app.engines.mega_roformer import spectral_device_for
from app.engines.roformer_worker import (
    TUNEFORGE_SOURCES,
    Roformer,
    _overlap_weight,
    chunked_predict,
    instrument_order,
    source_order_indices,
)


def _config(instruments: list[str], num_stems: int) -> dict[str, object]:
    return {"model": {"num_stems": num_stems}, "training": {"instruments": instruments}}


def test_instrument_order_follows_yaml_declaration_not_index_guess():
    config = _config(["bass", "drums", "other", "vocals", "guitar", "piano"], 6)

    assert instrument_order(config) == ("bass", "drums", "other", "vocals", "guitar", "piano")
    indices = source_order_indices(config, TUNEFORGE_SOURCES)
    assert indices == {
        "vocals": 3,
        "drums": 1,
        "bass": 0,
        "guitar": 4,
        "piano": 5,
        "other": 2,
    }


def test_instrument_order_rejects_mismatched_num_stems():
    config = _config(["bass", "drums", "other", "vocals", "guitar", "piano"], 5)

    with pytest.raises(ValueError, match="num_stems"):
        instrument_order(config)


def test_instrument_order_rejects_unknown_stem_sources():
    config = _config(["bass", "drums", "other", "vocals", "guitar", "strings"], 6)

    with pytest.raises(ValueError, match="TuneForge stem sources"):
        instrument_order(config)


def test_source_order_indices_reports_missing_requested_sources():
    config = _config(["bass", "drums", "other", "vocals", "guitar", "piano"], 6)

    with pytest.raises(ValueError, match="violin"):
        source_order_indices(config, ("violin",))


# --- device selection and alignment (regression coverage for the MPS mismatch) ---


def _tiny_roformer_config() -> dict[str, object]:
    # n_fft 16 gives 9 STFT bins, so freqs_per_bands must sum to 9.
    return {
        "model": {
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
            "num_stems": 6,
        }
    }


def _fake_istft(spec: torch.Tensor, **kwargs: object) -> torch.Tensor:
    # torch.istft has no meta kernel; return a shape/device-correct stand-in.
    return torch.zeros((spec.shape[0], kwargs["length"]), device=spec.device)


def test_roformer_device_property_follows_parameters() -> None:
    model = Roformer(_tiny_roformer_config())
    assert model.device == torch.device("cpu")


def test_forward_uses_parameter_device_when_input_is_left_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("torch.istft", _fake_istft)
    model = Roformer(_tiny_roformer_config())
    # meta is a real non-CPU torch device, so this exercises the mismatch without a GPU.
    model.to("meta")
    raw_audio = torch.zeros(1, 2, 96)
    assert raw_audio.device.type == "cpu"

    estimate = model(raw_audio)

    assert estimate.device == model.device == torch.device("meta")


def test_chunked_predict_moves_input_and_keeps_overlap_buffers_on_model_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("torch.istft", _fake_istft)
    model = Roformer(_tiny_roformer_config())
    model.to("meta")
    mix = torch.zeros(2, 96)

    output = chunked_predict(model, mix, chunk_size=64, num_overlap=2)

    assert output.device == model.device
    # The caller's tensor is not mutated; the move happens inside the predict path.
    assert mix.device.type == "cpu"


def test_cpu_device_run_stays_on_cpu() -> None:
    model = Roformer(_tiny_roformer_config())
    estimate = model(torch.zeros(1, 2, 64))
    assert estimate.device.type == "cpu"
    assert tuple(estimate.shape) == (1, 6, 2, 64)


def test_overlap_weight_is_created_on_requested_device() -> None:
    weight = _overlap_weight(8, 4, torch.device("meta"))
    assert weight.device.type == "meta"
    # Meta tensors carry no values; verify the fade shape with the CPU instance instead.
    cpu_weight = _overlap_weight(8, 4, torch.device("cpu"))
    assert float(cpu_weight[0]) == 0.0
    assert float(cpu_weight[4]) == 1.0


def test_spectral_path_stays_on_cpu_only_for_mps() -> None:
    assert spectral_device_for(torch.device("mps")) == torch.device("cpu")
    assert spectral_device_for(torch.device("cpu")) == torch.device("cpu")
    assert spectral_device_for(torch.device("cuda", 0)) == torch.device("cuda", 0)


def test_resolve_device_falls_back_from_mps_with_visible_event(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    events: list[dict[str, object]] = []
    monkeypatch.setattr(roformer_worker_module, "torch", fake_torch)
    monkeypatch.setattr(roformer_worker_module, "emit_runtime_event", lambda **payload: events.append(payload))

    assert roformer_worker_module._resolve_device("mps") == "cpu"

    assert events == [
        {
            "stage": "fallback",
            "stage_label": "Falling back from MPS to CPU.",
            "runtime_device": "cpu",
            "runtime_detail": "Roformer switched to CPU because the requested accelerator is unavailable.",
        }
    ]
