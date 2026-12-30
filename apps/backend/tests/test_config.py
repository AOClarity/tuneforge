from __future__ import annotations

from pathlib import Path

import pytest

from app.config import (
    _parse_additional_cors_origins,
    _parse_backend_host,
    _parse_preview_bitrate,
    _parse_preview_format,
    get_settings,
)

_BACKEND_HOST_ERROR = r"TUNEFORGE_HOST must be one of: 127\.0\.0\.1, localhost, 0\.0\.0\.0\."
_PREVIEW_FORMAT_ERROR = r"TUNEFORGE_PREVIEW_FORMAT must be one of: wav, m4a\."
_PREVIEW_BITRATE_ERROR = r"TUNEFORGE_PREVIEW_BITRATE must look like '192k'"


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", "127.0.0.1"),
        ("localhost", "localhost"),
        (" localhost ", "localhost"),
        ("0.0.0.0", "0.0.0.0"),
    ],
)
def test_backend_host_accepts_named_loopback_values(host: str, expected: str) -> None:
    assert _parse_backend_host(host) == expected


@pytest.mark.parametrize(
    "host",
    [
        "",
        " ",
        "8.8.8.8",
        "10.0.0.1",
        "192.168.1.10",
        "100.94.194.68",
        "example.com",
        "dev.local",
        "http://127.0.0.1",
        "https://localhost",
        "127.0.0.1:8765",
        "localhost:8765",
        "127.0.0.1/api",
        "localhost/api",
        "::1",
        "[::1]",
    ],
)
def test_backend_host_rejects_non_loopback_or_shaped_values(host: str) -> None:
    with pytest.raises(ValueError, match=_BACKEND_HOST_ERROR):
        _parse_backend_host(host)


def test_get_settings_uses_backend_host_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TUNEFORGE_HOST", " localhost ")
    get_settings.cache_clear()
    try:
        assert get_settings().backend_host == "localhost"
    finally:
        get_settings.cache_clear()


def test_get_settings_rejects_invalid_backend_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TUNEFORGE_HOST", "8.8.8.8")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValueError, match=_BACKEND_HOST_ERROR):
            get_settings()
    finally:
        get_settings.cache_clear()


def test_additional_cors_origins_accepts_loopback_http_origins() -> None:
    assert _parse_additional_cors_origins(
        "http://127.0.0.1:5173, http://localhost:1420/"
    ) == (
        "http://127.0.0.1:5173",
        "http://localhost:1420",
    )


def test_default_cors_origins_cover_the_ios_webview_origin(client) -> None:
    from app.main import DEFAULT_CORS_ORIGINS

    # Tauri v2 serves the iOS/macOS webview over the tauri://localhost custom
    # scheme, so media and API requests carry this Origin. It must stay allowed
    # for the iOS build to reach the remote backend.
    assert "tauri://localhost" in DEFAULT_CORS_ORIGINS
    response = client.options(
        "/api/v1/health",
        headers={
            "Origin": "tauri://localhost",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "tauri://localhost"


@pytest.mark.parametrize(
    "origin",
    [
        "https://127.0.0.1:5173",
        "http://0.0.0.0:5173",
        "http://example.com:5173",
        "http://127.0.0.1:5173/path",
        "http://127.0.0.1:999999",
        "http://127.0.0.1",
    ],
)
def test_additional_cors_origins_rejects_non_loopback_http_origins(origin: str) -> None:
    with pytest.raises(ValueError):
        _parse_additional_cors_origins(origin)


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_storage_defaults_use_shared_definition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str
) -> None:
    from app import storage_profile
    from app.config import _default_data_root

    relative = "Library/Application Support/Renamed" if platform == "darwin" else ".local/share/renamed"
    monkeypatch.setitem(storage_profile._PROFILE["backend"], platform, relative)
    monkeypatch.setattr(storage_profile.sys, "platform", platform)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("TUNEFORGE_DATA_DIR")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "ignored-xdg"))
    assert _default_data_root() == tmp_path / relative
    monkeypatch.setenv("TUNEFORGE_DATA_DIR", str(tmp_path / "explicit"))
    assert _default_data_root() == (tmp_path / "explicit").resolve()


def test_model_defaults_use_active_data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from app.utils.model_cache import model_cache_root

    monkeypatch.setenv("TUNEFORGE_DATA_DIR", str(tmp_path / "selected-profile"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "old-cache"))
    assert model_cache_root() == tmp_path / "selected-profile/cache/models/v1"
    assert get_settings().lyrics_cache_dir == model_cache_root() / "whisper"


@pytest.mark.parametrize("device", ["auto", "cpu", "mps", "cuda"])
def test_section_device_setting_preserves_explicit_selection(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    monkeypatch.setenv("TUNEFORGE_SECTION_DEVICE", f" {device.upper()} ")
    get_settings.cache_clear()
    assert get_settings().section_device == device


def test_section_device_defaults_to_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TUNEFORGE_SECTION_DEVICE", raising=False)
    get_settings.cache_clear()
    assert get_settings().section_device == "auto"


@pytest.mark.parametrize("fmt", ["wav", "m4a"])
def test_preview_format_accepts_supported_values(fmt: str) -> None:
    assert _parse_preview_format(fmt) == fmt


@pytest.mark.parametrize("fmt", ["WAV", " m4a "])
def test_preview_format_normalizes_case_and_whitespace(fmt: str) -> None:
    assert _parse_preview_format(fmt) == fmt.strip().lower()


@pytest.mark.parametrize("fmt", ["", " ", "opus", "mp3", "m4a;rm", "flac"])
def test_preview_format_rejects_unsupported_values(fmt: str) -> None:
    with pytest.raises(ValueError, match=_PREVIEW_FORMAT_ERROR):
        _parse_preview_format(fmt)


@pytest.mark.parametrize("bitrate", ["192k", "128k", "96k", "320k", " 256k "])
def test_preview_bitrate_accepts_supported_values(bitrate: str) -> None:
    assert _parse_preview_bitrate(bitrate) == bitrate.strip().lower()


@pytest.mark.parametrize(
    "bitrate",
    ["", " ", "192", "192K;rm", "abc", "192kbps", "192 k", "../x", "192k/", "12345k"],
)
def test_preview_bitrate_rejects_unsafe_values(bitrate: str) -> None:
    with pytest.raises(ValueError, match=_PREVIEW_BITRATE_ERROR):
        _parse_preview_bitrate(bitrate)


def test_get_settings_reads_preview_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TUNEFORGE_PREVIEW_FORMAT", "m4a")
    monkeypatch.setenv("TUNEFORGE_PREVIEW_BITRATE", "128k")
    get_settings.cache_clear()
    try:
        assert get_settings().preview_format == "m4a"
        assert get_settings().preview_bitrate == "128k"
    finally:
        get_settings.cache_clear()


def test_get_settings_defaults_preview_to_wav(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TUNEFORGE_PREVIEW_FORMAT", raising=False)
    monkeypatch.delenv("TUNEFORGE_PREVIEW_BITRATE", raising=False)
    get_settings.cache_clear()
    try:
        assert get_settings().preview_format == "wav"
        assert get_settings().preview_bitrate == "192k"
    finally:
        get_settings.cache_clear()


def test_get_settings_rejects_invalid_preview_format(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TUNEFORGE_PREVIEW_FORMAT", "opus")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValueError, match=_PREVIEW_FORMAT_ERROR):
            get_settings()
    finally:
        get_settings.cache_clear()
