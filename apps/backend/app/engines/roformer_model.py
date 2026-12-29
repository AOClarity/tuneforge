"""Catalog resolution and cache checks for the pinned six-stem BS-Roformer SW model."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from app.utils.model_cache import (
    MODEL_CATALOG,
    ExpectedModelFile,
    InvalidModelFile,
    ModelArtifact,
    expected_model_files,
    invalid_model_files,
    model_cache_root,
)

ROFORMER_FAMILY = "bs-roformer-sw"
ROFORMER_CATALOG_KEY = "bs_roformer_sw"
ROFORMER_CHECKPOINT_FILENAME = "BS-Rofo-SW-Fixed.ckpt"
ROFORMER_CONFIG_FILENAME = "BS-Rofo-SW-Fixed.yaml"

ROFORMER_ARTIFACTS = tuple(
    ModelArtifact.from_catalog(entry) for entry in MODEL_CATALOG[ROFORMER_CATALOG_KEY]
)


def roformer_artifacts() -> tuple[ModelArtifact, ...]:
    return ROFORMER_ARTIFACTS


def expected_roformer_files(
    *, family_root: Path | None = None
) -> tuple[ExpectedModelFile, ...]:
    return expected_model_files(ROFORMER_FAMILY, ROFORMER_ARTIFACTS, family_root=family_root)


def roformer_checkpoint_path(*, family_root: Path | None = None) -> Path:
    return _artifact_path(ROFORMER_CHECKPOINT_FILENAME, family_root=family_root)


def roformer_config_path(*, family_root: Path | None = None) -> Path:
    return _artifact_path(ROFORMER_CONFIG_FILENAME, family_root=family_root)


def _artifact_path(name: str, *, family_root: Path | None = None) -> Path:
    for expected_file in expected_roformer_files(family_root=family_root):
        if expected_file.path.name == name:
            return expected_file.path
    root = family_root or model_cache_root() / ROFORMER_FAMILY
    return root / "unsupported" / name


def invalid_roformer_files(*, family_root: Path | None = None) -> tuple[InvalidModelFile, ...]:
    return invalid_model_files(expected_roformer_files(family_root=family_root))


def roformer_dependency_status() -> tuple[bool, str | None]:
    """Report whether the tensor inference stack is importable without importing it."""
    for module, label in (
        ("torch", "PyTorch"),
        ("einops", "einops"),
        ("rotary_embedding_torch", "rotary-embedding-torch"),
        ("soundfile", "soundfile"),
    ):
        if importlib.util.find_spec(module) is None:
            return False, f"{label} is required to run the BS-Roformer model."
    return True, None
