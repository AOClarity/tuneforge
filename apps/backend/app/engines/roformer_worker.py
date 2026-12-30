"""Isolated BS-Roformer separation for the pinned six-stem SW checkpoint.

The checkpoint is loaded with ``weights_only=True`` so no pickle callables run.
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, cast

import soundfile as sf
import torch
import yaml
from einops import rearrange
from rotary_embedding_torch import RotaryEmbedding
from torch import Tensor, nn

from app.engines.mega_roformer import (
    BandSplit,
    MaskEstimator,
    RMSNorm,
    Transformer,
    spectral_device_for,
)
from app.runtime_status import emit_runtime_event
from app.utils.torch_runtime import choose_torch_device

# TuneForge stem source names accepted by services/stem_models.py.
TUNEFORGE_SOURCES = ("vocals", "drums", "bass", "guitar", "piano", "other")
# weights_only torch.load only yields these container/tensor types for a tensor table.
ALLOWED_SAFETYPES = {torch.Tensor, nn.Parameter, OrderedDict}


class _ConfigLoader(yaml.SafeLoader):
    """The pinned config uses the sequence-only Python tuple tag."""


def _load_tuple(loader: _ConfigLoader, node: yaml.SequenceNode) -> tuple[Any, ...]:
    return tuple(loader.construct_sequence(node, deep=True))


_ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple", _load_tuple)


class Roformer(nn.Module):
    """BS-RoFormer with config-driven head count and band layout."""

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        model = config["model"]
        dim, heads, dim_head = (int(model[key]) for key in ("dim", "heads", "dim_head"))
        time_rotary = RotaryEmbedding(dim=dim_head)
        freq_rotary = RotaryEmbedding(dim=dim_head)
        self.layers = nn.ModuleList(
            nn.ModuleList(
                [
                    Transformer(dim, heads, dim_head, time_rotary),
                    Transformer(dim, heads, dim_head, freq_rotary),
                ]
            )
            for _ in range(int(model["depth"]))
        )
        self.final_norm = RMSNorm(dim)
        self.n_fft = int(model["stft_n_fft"])
        self.hop = int(model["stft_hop_length"])
        self.win_length = int(model["stft_win_length"])
        self.stft_kwargs: dict[str, Any] = dict(
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win_length,
            normalized=model["stft_normalized"],
        )
        # The yaml lists band widths; the model flattens each bin's stereo complex pair.
        self.band_dims = tuple(4 * int(size) for size in model["freqs_per_bands"])
        self.band_split = BandSplit(dim, self.band_dims)
        self.mask_estimators = nn.ModuleList(
            MaskEstimator(dim, self.band_dims, int(model["mlp_expansion_factor"]))
            for _ in range(int(model["num_stems"]))
        )

    def forward(self, raw_audio: Tensor) -> Tensor:
        # Parameters are authoritative: an input left on CPU still runs on the accelerator
        # the weights were moved to, instead of mismatching devices inside the first layer.
        device = self.device
        if raw_audio.device != device:
            raw_audio = raw_audio.to(device)
        spectral_device = spectral_device_for(device)
        window = torch.hann_window(self.win_length, device=spectral_device)
        spectrum = torch.stft(
            raw_audio.flatten(0, 1).to(spectral_device),
            **self.stft_kwargs,
            window=window,
            return_complex=True,
        )
        spectrum = rearrange(torch.view_as_real(spectrum), "(b s) f t c -> b (f s) t c", s=2)
        x = self.band_split(rearrange(spectrum, "b f t c -> b t (f c)").to(device))

        for layer in self.layers:
            time_transformer, freq_transformer = cast(nn.ModuleList, layer)
            batch, time, bands, _ = x.shape
            x = time_transformer(rearrange(x, "b t f d -> (b f) t d"))
            x = rearrange(x, "(b f) t d -> (b t) f d", b=batch, f=bands)
            x = freq_transformer(x)
            x = rearrange(x, "(b t) f d -> b t f d", b=batch, t=time)

        x = self.final_norm(x)
        masks = torch.stack([estimator(x) for estimator in self.mask_estimators], dim=1)
        masks = rearrange(masks, "b n t (f c) -> b n f t c", c=2)
        masked = torch.view_as_complex(spectrum.unsqueeze(1)) * torch.view_as_complex(masks.to(spectral_device))
        masked = rearrange(masked, "b n (f s) t -> (b n s) f t", s=2)
        masked = masked.index_fill(1, torch.tensor([0], device=spectral_device), 0.0)
        audio = torch.istft(masked, **self.stft_kwargs, window=window, length=raw_audio.shape[-1])
        return rearrange(
            audio, "(b n s) t -> b n s t", s=2, n=len(self.mask_estimators)
        ).to(device)


def load_roformer(config_path: Path, checkpoint_path: Path) -> tuple[Roformer, dict[str, Any]]:
    """Load the pinned yaml + checkpoint, verifying every tensor name and shape."""
    config = yaml.load(config_path.read_bytes(), Loader=_ConfigLoader)
    if not isinstance(config, dict) or "model" not in config:
        raise ValueError("Roformer config is missing a model section.")
    model = Roformer(config)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    if type(state) not in ALLOWED_SAFETYPES:
        raise ValueError("Invalid Roformer checkpoint tensor table.")
    expected = model.state_dict()
    prefixes = sorted({name.split(".", 1)[0] for name in state})
    if set(state.keys()) != set(expected.keys()):
        # Some releases wrap the tensor table in a single "state_dict"-style prefix.
        top = prefixes[0] if len(prefixes) == 1 else None
        if top is None or not all(name.startswith(f"{top}.") for name in state):
            raise ValueError("Roformer checkpoint tensor names do not match the config.")
        state = OrderedDict((name[len(top) + 1 :], tensor) for name, tensor in state.items())
        if set(state.keys()) != set(expected.keys()):
            raise ValueError("Roformer checkpoint tensor names do not match the config.")
    for name, tensor in state.items():
        if (
            type(tensor) not in {torch.Tensor, nn.Parameter}
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.shape != expected[name].shape
        ):
            raise ValueError("Invalid Roformer checkpoint tensor contract.")
    model.load_state_dict(state, strict=True, assign=True)
    return model.float().eval(), config


def instrument_order(config: dict[str, Any]) -> tuple[str, ...]:
    """Return model output rows in the yaml's declared instrument order."""
    instruments = config.get("training", {}).get("instruments")
    if not isinstance(instruments, list) or len(instruments) != int(config["model"]["num_stems"]):
        raise ValueError("Roformer config instruments do not match num_stems.")
    names = tuple(str(item) for item in instruments)
    if len(set(names)) != len(names) or not set(names) <= set(TUNEFORGE_SOURCES):
        raise ValueError("Roformer config instruments are not TuneForge stem sources.")
    return names


def source_order_indices(config: dict[str, Any], sources: tuple[str, ...]) -> dict[str, int]:
    names = instrument_order(config)
    missing = [source for source in sources if source not in names]
    if missing:
        raise ValueError(f"Roformer does not produce the requested stem sources: {', '.join(missing)}.")
    return {source: names.index(source) for source in sources}


def _overlap_weight(chunk_size: int, hop: int, device: torch.device) -> Tensor:
    """Linear fade over the overlap region so overlap-add never divides by zero."""
    weight = torch.ones(chunk_size, device=device)
    weight[:hop] = torch.linspace(0.0, 1.0, hop, device=device)
    weight[-hop:] = torch.linspace(1.0, 0.0, hop, device=device)
    return weight


def chunked_predict(
    model: Roformer,
    mix: Tensor,
    *,
    chunk_size: int,
    num_overlap: int,
) -> Tensor:
    """Run overlap-added chunked inference over a padded, hop-stepped timeline."""
    if num_overlap < 1:
        raise ValueError("Roformer chunk overlap must be at least one.")
    # The model device is authoritative for the overlap buffers too, so CPU-resident
    # accumulators never mix with accelerator-resident predictions.
    device = model.device
    if mix.device != device:
        mix = mix.to(device)
    hop = max(1, chunk_size // num_overlap)
    length = mix.shape[-1]
    total = length
    if length >= chunk_size:
        # Pad so the final overlap-hopping chunk ends exactly on the last sample.
        total = length + (chunk_size - length % chunk_size) % chunk_size
    padded = torch.nn.functional.pad(mix.unsqueeze(0), (0, max(0, total - length)))
    if padded.shape[-1] < chunk_size:
        padded = torch.nn.functional.pad(padded, (0, chunk_size - padded.shape[-1]))

    n_stems = len(model.mask_estimators)
    channels = mix.shape[0]
    totals = torch.zeros((n_stems, channels, padded.shape[-1]), device=device)
    weights = torch.zeros(padded.shape[-1], device=device)
    window = _overlap_weight(chunk_size, min(hop, chunk_size // 2), device)
    starts = list(range(0, padded.shape[-1] - chunk_size + 1, hop))
    if not starts:
        starts = [0]
    for index, start in enumerate(starts):
        chunk = padded[..., start : start + chunk_size]
        prediction = model(chunk)[0]
        totals[..., start : start + chunk_size] += prediction * window
        weights[start : start + chunk_size] += window
        emit_runtime_event(progress=15 + 70 * (index + 1) // len(starts))
    output = totals / weights.clamp_min(1e-8)
    return output[..., :length]


def _parse_stem_outputs(values: list[str]) -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    for value in values:
        source, separator, raw_path = value.partition("=")
        if not separator or not source or not raw_path:
            raise ValueError(f"Invalid --stem value: {value}")
        outputs[source] = Path(raw_path)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Separate stems using BS-Roformer.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stem", action="append", default=[])
    parser.add_argument("--vocals")
    parser.add_argument("--instrumental")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--float-output", action="store_true")
    return parser.parse_args()


def _resolve_device(requested_device: str) -> str:
    try:
        return choose_torch_device(requested_device, torch_module=torch)
    except RuntimeError:
        normalized = requested_device.strip().lower()
        if normalized in {"mps", "cuda"}:
            emit_runtime_event(
                stage="fallback",
                stage_label=f"Falling back from {normalized.upper()} to CPU.",
                runtime_device="cpu",
                runtime_detail="Roformer switched to CPU because the requested accelerator is unavailable.",
            )
            return "cpu"
        raise


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    source_path = Path(args.source)
    device_name = _resolve_device(args.device)
    model, config = load_roformer(Path(args.config), Path(args.checkpoint))
    audio_cfg = config["audio"]
    inference_cfg = config.get("inference", {})
    sample_rate = int(audio_cfg["sample_rate"])
    channels = int(audio_cfg["num_channels"])
    chunk_size = int(audio_cfg["chunk_size"])
    num_overlap = int(inference_cfg.get("num_overlap", 2))
    _ = int(inference_cfg.get("dim_t", audio_cfg.get("dim_t", 0)))  # rotary derives length from input

    emit_runtime_event(
        stage="loading_model",
        stage_label=f"Loading BS-Roformer model on {device_name.upper()}.",
        runtime_device=device_name,
    )
    mix, _ = sf.read(source_path, always_2d=True, dtype="float32")
    mix = torch.from_numpy(mix.T.copy())
    if mix.shape[0] != channels:
        raise ValueError("Roformer input channel count does not match the config.")
    device = torch.device(device_name)
    model.to(device)
    # sf.read yields a CPU tensor; move it to the resolved device before inference so the
    # forward path (and the chunked overlap buffers) never see a CPU/accelerator mismatch.
    mix = mix.to(device)

    emit_runtime_event(
        stage="processing",
        stage_label=f"Separating stems on {device_name.upper()}.",
        runtime_device=device_name,
    )
    with torch.inference_mode():
        estimates = chunked_predict(
            model, mix, chunk_size=chunk_size, num_overlap=num_overlap
        ).cpu()

    emit_runtime_event(stage="writing", stage_label="Writing separated stems.", runtime_device=device_name)
    stem_outputs = _parse_stem_outputs(args.stem)
    if not stem_outputs:
        if not args.vocals or not args.instrumental:
            raise ValueError("--vocals and --instrumental are required when --stem is not used.")
        names = instrument_order(config)
        vocal_index = names.index("vocals")
        vocal_path = Path(args.vocals)
        instrumental_path = Path(args.instrumental)
        vocals = estimates[vocal_index]
        instrumental = estimates[[i for i in range(len(names)) if i != vocal_index]].sum(dim=0)
        vocal_path.parent.mkdir(parents=True, exist_ok=True)
        instrumental_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(vocal_path, vocals.transpose(0, 1).numpy(), sample_rate)
        sf.write(instrumental_path, instrumental.transpose(0, 1).numpy(), sample_rate)
        written_sources = ["vocals", "instrumental"]
    else:
        indices = source_order_indices(config, tuple(stem_outputs))
        written_sources = []
        for source, output_path in stem_outputs.items():
            estimate = estimates[indices[source]]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(
                output_path,
                estimate.transpose(0, 1).numpy(),
                sample_rate,
                subtype="FLOAT" if args.float_output else None,
            )
            written_sources.append(source)

    print(
        json.dumps(
            {
                "engine": "roformer",
                "model": "bs_roformer_sw",
                "requested_device": args.device,
                "device": device_name,
                "sources": written_sources,
            }
        )
    )


if __name__ == "__main__":
    main()
