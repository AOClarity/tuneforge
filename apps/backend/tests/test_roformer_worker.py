from __future__ import annotations

import pytest

from app.engines.roformer_worker import (
    TUNEFORGE_SOURCES,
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
