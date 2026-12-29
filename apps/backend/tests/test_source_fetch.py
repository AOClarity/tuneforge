from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.services import source_fetch
from app.services.source_fetch import (
    NavidromeAuthError,
    NavidromeTrackUnavailableError,
    SourceFetchError,
    SourceToolMissingError,
    YouTubeBotCheckError,
    fetch_navidrome,
    fetch_youtube,
)


class _Completed:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _write_fake_wav(path: Path, size: int = 2048) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + b"\x00" * (size - 4))


def _yt_dlp_ok(stdout_path: Path, duration: str = "180.0") -> _Completed:
    return _Completed(stdout=f"{stdout_path}\n{duration}\n")


@pytest.fixture
def tool_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """Stub _require_tool and the ffmpeg conversion so no external binaries run."""
    calls: dict[str, list[str]] = {"yt_dlp": [], "ffmpeg": []}

    def fake_require_tool(name: str, configured: str | None = None) -> str:
        return f"/usr/bin/{name}"

    monkeypatch.setattr(source_fetch, "_require_tool", fake_require_tool)

    def fake_convert(source: Path, destination: Path) -> Path:
        calls["ffmpeg"].append(str(destination))
        _write_fake_wav(destination)
        return destination

    monkeypatch.setattr(source_fetch, "_convert_to_wav", fake_convert)

    def fake_probe(path: Path) -> dict[str, Any]:
        return {"duration_seconds": 180.0, "sample_rate": 48000, "channels": 2, "codec_name": "pcm_s16le"}

    monkeypatch.setattr(source_fetch, "_probe_audio", fake_probe)
    return calls


def _install_yt_dlp(
    monkeypatch: pytest.MonkeyPatch,
    calls: dict[str, list[str]],
    script: list[_Completed],
) -> None:
    queue = list(script)

    def fake_run(args: list[str]) -> subprocess.CompletedProcess[str]:
        calls["yt_dlp"].append(" ".join(args))
        result = queue.pop(0)
        return subprocess.CompletedProcess(
            args=args,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )

    monkeypatch.setattr(source_fetch, "_run_yt_dlp", fake_run)


def test_missing_yt_dlp_binary_raises_typed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(source_fetch.shutil, "which", lambda name: None)
    with pytest.raises(SourceToolMissingError):
        fetch_youtube("dQw4w9WgXcQ", Path("/tmp/does-not-matter"))


def test_youtube_arg_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_stubs: dict[str, list[str]]
) -> None:
    work_audio = tmp_path / "download" / "abc123.wav"
    _write_fake_wav(work_audio)
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    # Simulate yt-dlp writing into the temp work dir; capture the -o template.
    produced = work_dir / "dQw4w9WgXcQ.wav"

    def fake_run(args: list[str]) -> subprocess.CompletedProcess[str]:
        tool_stubs["yt_dlp"].append(" ".join(args))
        _write_fake_wav(produced)
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout=f"{produced}\n200.0\n", stderr=""
        )

    monkeypatch.setattr(source_fetch, "_run_yt_dlp", fake_run)

    result = fetch_youtube("https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_path / "cache")

    assert result.name == "dQw4w9WgXcQ.wav"
    assert result.exists()
    joined = tool_stubs["yt_dlp"][0]
    assert "-f bestaudio" in joined
    assert "--audio-format wav" in joined
    assert "--no-playlist" in joined
    assert "%(id)s.%(ext)s" in joined
    assert "dQw4w9WgXcQ" in joined


def test_youtube_search_term_becomes_ytsearch_pseudo_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_stubs: dict[str, list[str]]
) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    def fake_run(args: list[str]) -> subprocess.CompletedProcess[str]:
        tool_stubs["yt_dlp"].append(" ".join(args))
        if "id" in args:  # the id-resolution call
            return subprocess.CompletedProcess(args=args, returncode=0, stdout="xyz789abcde\n", stderr="")
        produced = work_dir / "xyz789abcde.wav"
        _write_fake_wav(produced)
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout=f"{produced}\n200.0\n", stderr=""
        )

    monkeypatch.setattr(source_fetch, "_run_yt_dlp", fake_run)

    fetch_youtube("BTS Run Japanese Ver", tmp_path / "cache")

    assert "ytsearch1:BTS Run Japanese Ver" in tool_stubs["yt_dlp"][0]
    assert tool_stubs["yt_dlp"][-1].endswith("https://www.youtube.com/watch?v=xyz789abcde")


def test_youtube_cache_hit_skips_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_stubs: dict[str, list[str]]
) -> None:
    cache = tmp_path / "cache"
    cached = cache / "dQw4w9WgXcQ.wav"
    _write_fake_wav(cached)
    mtime_before = cached.stat().st_mtime_ns

    def fail_run(args: list[str]) -> subprocess.CompletedProcess[str]:
        tool_stubs["yt_dlp"].append(" ".join(args))
        raise AssertionError("yt-dlp must not be called on a cache hit")

    monkeypatch.setattr(source_fetch, "_run_yt_dlp", fail_run)

    result = fetch_youtube("https://youtu.be/dQw4w9WgXcQ", cache)

    assert result == cached
    assert tool_stubs["yt_dlp"] == []
    assert cached.stat().st_mtime_ns == mtime_before


def test_youtube_bot_check_without_cookies_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_stubs: dict[str, list[str]]
) -> None:
    _install_yt_dlp(
        monkeypatch,
        tool_stubs,
        [_Completed(returncode=1, stderr="ERROR: Sign in to confirm you're not a bot")],
    )

    with pytest.raises(YouTubeBotCheckError):
        fetch_youtube("https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_path / "cache")

    assert len(tool_stubs["yt_dlp"]) == 1


def test_youtube_bot_check_retries_once_with_cookies_from_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_stubs: dict[str, list[str]]
) -> None:
    cache = tmp_path / "cache"
    produced = tmp_path / "retry.wav"

    def fake_run(args: list[str]) -> subprocess.CompletedProcess[str]:
        tool_stubs["yt_dlp"].append(" ".join(args))
        if "--cookies-from-browser chrome" in " ".join(args):
            _write_fake_wav(produced)
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout=f"{produced}\n111.0\n", stderr=""
            )
        return subprocess.CompletedProcess(
            args=args,
            returncode=1,
            stdout="",
            stderr="ERROR: Sign in to confirm you're not a bot",
        )

    monkeypatch.setattr(source_fetch, "_run_yt_dlp", fake_run)

    result = fetch_youtube(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        cache,
        cookies_from_browser=True,
    )

    assert result.exists()
    assert len(tool_stubs["yt_dlp"]) == 2
    assert "--cookies-from-browser chrome" in tool_stubs["yt_dlp"][1]


def test_youtube_bot_check_persisting_after_retry_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_stubs: dict[str, list[str]]
) -> None:
    bot = _Completed(returncode=1, stderr="ERROR: Sign in to confirm you're not a bot")
    _install_yt_dlp(monkeypatch, tool_stubs, [bot, bot])

    with pytest.raises(YouTubeBotCheckError):
        fetch_youtube(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            tmp_path / "cache",
            cookies_from_browser=True,
        )

    assert len(tool_stubs["yt_dlp"]) == 2


def test_youtube_failure_leaves_no_cache_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_stubs: dict[str, list[str]]
) -> None:
    cache = tmp_path / "cache"
    _install_yt_dlp(
        monkeypatch,
        tool_stubs,
        [_Completed(returncode=1, stderr="ERROR: Video unavailable")],
    )

    with pytest.raises(SourceFetchError):
        fetch_youtube("https://www.youtube.com/watch?v=dQw4w9WgXcQ", cache)

    assert not (cache / "dQw4w9WgXcQ.wav").exists()
    assert not list(cache.glob("*")) if cache.exists() else True


def test_subsonic_auth_params_use_md5_token() -> None:
    params = source_fetch._subsonic_auth_params("alice", "s3cret", "abc123")
    assert params["u"] == "alice"
    assert params["s"] == "abc123"
    assert params["t"] == hashlib.md5(b"s3cretabc123").hexdigest()
    assert params["v"] == "1.16.1"
    assert params["c"] == "TuneForge"
    assert params["f"] == "json"


def _patch_httpx(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> None:
    transport = httpx.MockTransport(handler)
    original_client = httpx.Client

    def factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr(source_fetch.httpx, "Client", factory)


def test_navidrome_401_raises_credential_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/rest/getSong")
        return httpx.Response(401, json={"subsonic-response": {"status": "failed"}})

    _patch_httpx(monkeypatch, handler)

    with pytest.raises(NavidromeAuthError) as exc_info:
        fetch_navidrome(
            "abcdef0123456789abcdef0123456789",
            base_url="http://nas:4533",
            username="alice",
            password="wrong",
            cache_dir=tmp_path,
        )
    assert "credentials" in exc_info.value.message


def test_navidrome_empty_stream_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/rest/getSong"):
            return httpx.Response(
                200,
                json={"subsonic-response": {"status": "ok", "song": {"id": "abc12345"}}},
            )
        return httpx.Response(200, content=b"")

    _patch_httpx(monkeypatch, handler)

    with pytest.raises(SourceFetchError):
        fetch_navidrome(
            "abc12345",
            base_url="http://nas:4533",
            username="alice",
            password="pw",
            cache_dir=tmp_path,
        )
    assert list(tmp_path.glob("*.wav")) == []


def test_navidrome_search3_resolves_track_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_stubs: dict[str, list[str]]
) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path.endswith("/rest/search3"):
            return httpx.Response(
                200,
                json={
                    "subsonic-response": {
                        "status": "ok",
                        "searchResult3": {"song": [{"id": "track0001"}]},
                    }
                },
            )
        if request.url.path.endswith("/rest/getSong"):
            return httpx.Response(
                200,
                json={"subsonic-response": {"status": "ok", "song": {"id": "track0001"}}},
            )
        return httpx.Response(200, content=b"RIFF" + b"\x00" * 64)

    _patch_httpx(monkeypatch, handler)

    result = fetch_navidrome(
        "kind of blue",
        base_url="http://nas:4533",
        username="alice",
        password="pw",
        cache_dir=tmp_path,
    )

    assert result.name == "track0001.wav"
    assert any(path.endswith("/rest/search3") for path in seen)
    assert any(path.endswith("/rest/getSong") for path in seen)
    assert any(path.endswith("/rest/stream") for path in seen)


def test_navidrome_missing_song_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/rest/getSong"):
            return httpx.Response(200, json={"subsonic-response": {"status": "ok"}})
        return httpx.Response(200, content=b"")

    _patch_httpx(monkeypatch, handler)

    with pytest.raises(NavidromeTrackUnavailableError):
        fetch_navidrome(
            "abc12345",
            base_url="http://nas:4533",
            username="alice",
            password="pw",
            cache_dir=tmp_path,
        )


def test_navidrome_missing_credentials_raises(tmp_path: Path) -> None:
    with pytest.raises(SourceFetchError) as exc_info:
        fetch_navidrome(
            "abc12345",
            base_url="http://nas:4533",
            username="",
            password="",
            cache_dir=tmp_path,
        )
    assert "NAVIDROME_USER" in exc_info.value.message


def test_cli_youtube_prints_path_and_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool_stubs: dict[str, list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache = tmp_path / "cache"
    work = tmp_path / "work"
    work.mkdir()

    def fake_run(args: list[str]) -> subprocess.CompletedProcess[str]:
        tool_stubs["yt_dlp"].append(" ".join(args))
        produced = work / "dQw4w9WgXcQ.wav"
        _write_fake_wav(produced)
        return subprocess.CompletedProcess(args=args, returncode=0, stdout=f"{produced}\n123.5\n", stderr="")

    monkeypatch.setattr(source_fetch, "_run_yt_dlp", fake_run)

    code = source_fetch._cli(["youtube", "dQw4w9WgXcQ", "--out", str(cache)])

    assert code == 0
    out = capsys.readouterr().out
    assert str(cache / "dQw4w9WgXcQ.wav") in out
    assert "duration_seconds=180.0" in out


def test_convert_to_wav_forces_wav_format_for_partial_suffix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The temp target ends in `.partial`, so ffmpeg needs an explicit `-f wav` muxer."""
    seen: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        _write_fake_wav(Path(command[-1]))
        return subprocess.CompletedProcess(args=command, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(source_fetch, "_require_tool", lambda name, configured=None: f"/usr/bin/{name}")
    monkeypatch.setattr(source_fetch.subprocess, "run", fake_run)

    source = tmp_path / "track.src"
    source.write_bytes(b"not empty")
    destination = tmp_path / ".track.wav.partial"

    source_fetch._convert_to_wav(source, destination)

    command = seen[-1]
    assert command[command.index("-f") + 1] == "wav"
    assert command[-1] == str(destination)