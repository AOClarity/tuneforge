from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
from fastapi import status

from app.config import get_settings
from app.errors import AppError

SUBSONIC_API_VERSION = "1.16.1"
SUBSONIC_CLIENT_NAME = "TuneForge"
TARGET_SAMPLE_RATE = 48_000
TARGET_CHANNELS = 2

_YOUTUBE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_URL_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be")
_BOT_CHECK_MARKERS = (
    "sign in to confirm you're not a bot",
    "sign in to confirm you are not a bot",
    "confirm you're not a bot",
)


class SourceFetchError(AppError):
    """Typed failure for a user-supplied source reference."""

    def __init__(self, code: str, message: str, *, status_code: int, details: dict[str, Any] | None = None) -> None:
        super().__init__(code, message, status_code=status_code, details=details)


class YouTubeBotCheckError(SourceFetchError):
    """YouTube refused the request with a bot challenge."""

    def __init__(self, message: str) -> None:
        super().__init__(
            "SOURCE_YOUTUBE_BOT_CHECK",
            message,
            status_code=status.HTTP_502_BAD_GATEWAY,
        )


class SourceToolMissingError(SourceFetchError):
    """A required host binary (yt-dlp / ffmpeg / ffprobe) is not installed."""

    def __init__(self, tool: str) -> None:
        super().__init__(
            "SOURCE_TOOL_MISSING",
            f"Required host tool is not available: {tool}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            details={"tool": tool},
        )


class NavidromeAuthError(SourceFetchError):
    """Navidrome rejected the supplied credentials."""

    def __init__(self, status_value: int) -> None:
        super().__init__(
            "SOURCE_NAVIDROME_AUTH",
            "Navidrome rejected the configured credentials (HTTP "
            f"{status_value}). Check NAVIDROME_USER / NAVIDROME_PASSWORD.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            details={"remote_status": status_value},
        )


class NavidromeTrackUnavailableError(SourceFetchError):
    """The requested Navidrome track has no playable file."""

    def __init__(self, message: str) -> None:
        super().__init__(
            "SOURCE_NAVIDROME_TRACK_UNAVAILABLE",
            message,
            status_code=status.HTTP_404_NOT_FOUND,
        )


def _require_tool(name: str, configured: str | None = None) -> str:
    candidate = configured if configured else shutil.which(name)
    if not candidate:
        raise SourceToolMissingError(name)
    if os.sep in candidate:
        if not Path(candidate).exists():
            raise SourceToolMissingError(name)
        return candidate
    resolved = shutil.which(candidate)
    if not resolved:
        raise SourceToolMissingError(name)
    return resolved


def _youtube_video_id(ref: str) -> str | None:
    text = ref.strip()
    if _YOUTUBE_ID_PATTERN.match(text):
        return text
    if "://" not in text:
        return None
    parsed = urlparse(text)
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_URL_HOSTS:
        return None
    if host == "youtu.be":
        candidate = parsed.path.lstrip("/").split("/")[0]
        return candidate if _YOUTUBE_ID_PATTERN.match(candidate) else None
    query_values = parse_qs(parsed.query).get("v")
    query_id = query_values[0] if query_values else None
    if query_id and _YOUTUBE_ID_PATTERN.match(query_id):
        return query_id
    for prefix in ("/shorts/", "/embed/", "/live/"):
        if parsed.path.startswith(prefix):
            candidate = parsed.path[len(prefix) :].split("/")[0]
            if _YOUTUBE_ID_PATTERN.match(candidate):
                return candidate
    return None


def _cache_path(cache_dir: Path, key: str) -> Path:
    return Path(cache_dir) / f"{key}.wav"


def _probe_audio(path: Path) -> dict[str, Any]:
    probe = _require_tool("ffprobe", get_settings().ffprobe_path)
    command = [
        probe,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels,codec_name",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise SourceToolMissingError("ffprobe") from exc
    except subprocess.CalledProcessError as exc:
        raise SourceFetchError(
            "SOURCE_AUDIO_UNREADABLE",
            "The fetched audio could not be decoded.",
            status_code=status.HTTP_502_BAD_GATEWAY,
        ) from exc
    payload = json.loads(result.stdout or "{}")
    stream = (payload.get("streams") or [{}])[0]
    fmt = payload.get("format") or {}
    duration = fmt.get("duration")
    return {
        "duration_seconds": float(duration) if duration is not None else None,
        "sample_rate": int(stream["sample_rate"]) if stream.get("sample_rate") else None,
        "channels": int(stream["channels"]) if stream.get("channels") else None,
        "codec_name": stream.get("codec_name"),
    }


def _convert_to_wav(source: Path, destination: Path) -> Path:
    ffmpeg = _require_tool("ffmpeg", get_settings().ffmpeg_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vn",
        "-map",
        "0:a:0",
        "-ac",
        str(TARGET_CHANNELS),
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(destination),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise SourceToolMissingError("ffmpeg") from exc
    except subprocess.CalledProcessError as exc:
        raise SourceFetchError(
            "SOURCE_AUDIO_CONVERSION_FAILED",
            "FFmpeg could not convert the fetched audio to wav.",
            status_code=status.HTTP_502_BAD_GATEWAY,
        ) from exc
    if destination.stat().st_size <= 0:
        destination.unlink(missing_ok=True)
        raise SourceFetchError(
            "SOURCE_AUDIO_CONVERSION_FAILED",
            "FFmpeg produced an empty wav file.",
            status_code=status.HTTP_502_BAD_GATEWAY,
        )
    return destination


def _run_yt_dlp(args: list[str]) -> subprocess.CompletedProcess[str]:
    binary = _require_tool("yt-dlp")
    return subprocess.run([binary, *args], capture_output=True, text=True)


def _yt_dlp_error_text(result: subprocess.CompletedProcess[str]) -> str:
    return f"{result.stderr or ''}\n{result.stdout or ''}".strip()


def _is_bot_check(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _BOT_CHECK_MARKERS)


def _youtube_target(ref: str) -> str:
    """A bare search term has to be handed to yt-dlp as a `ytsearch1:` pseudo-URL."""
    stripped = ref.strip()
    if "://" in stripped or stripped.startswith("ytsearch"):
        return stripped
    return f"ytsearch1:{stripped}"


def _download_youtube_audio(
    ref: str,
    work_dir: Path,
    *,
    cookies_from_browser: bool,
) -> tuple[Path, dict[str, Any]]:
    base_args = [
        "-f",
        "bestaudio",
        "--no-playlist",
        "-x",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "--print",
        "after_move:filepath",
        "--print",
        "after_move:duration",
        "-o",
        str(work_dir / "%(id)s.%(ext)s"),
        _youtube_target(ref),
    ]
    result = _run_yt_dlp(base_args)
    if result.returncode != 0:
        text = _yt_dlp_error_text(result)
        if _is_bot_check(text):
            if cookies_from_browser:
                retry_args = [
                    base_args[0],
                    "--cookies-from-browser",
                    "chrome",
                    *base_args[1:],
                ]
                result = _run_yt_dlp(retry_args)
                if result.returncode != 0:
                    retry_text = _yt_dlp_error_text(result)
                    if _is_bot_check(retry_text):
                        raise YouTubeBotCheckError(
                            "YouTube requires a sign-in confirmation. Log into YouTube in Chrome and retry."
                        )
                    raise SourceFetchError(
                        "SOURCE_YOUTUBE_DOWNLOAD_FAILED",
                        f"yt-dlp failed: {_yt_dlp_error_text(result)}",
                        status_code=status.HTTP_502_BAD_GATEWAY,
                    )
            else:
                raise YouTubeBotCheckError(
                    "YouTube requires a sign-in confirmation. Pass --cookies-from-browser chrome to retry."
                )
        else:
            raise SourceFetchError(
                "SOURCE_YOUTUBE_DOWNLOAD_FAILED",
                f"yt-dlp failed: {text}",
                status_code=status.HTTP_502_BAD_GATEWAY,
            )

    lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    if len(lines) < 2:
        raise SourceFetchError(
            "SOURCE_YOUTUBE_DOWNLOAD_FAILED",
            "yt-dlp did not report an output file.",
            status_code=status.HTTP_502_BAD_GATEWAY,
        )
    output_path = Path(lines[0])
    duration_raw = lines[1]
    try:
        reported_duration = float(duration_raw)
    except ValueError:  # pragma: no cover - defensive
        reported_duration = 0.0
    if not output_path.exists() or output_path.stat().st_size <= 0:
        raise SourceFetchError(
            "SOURCE_YOUTUBE_DOWNLOAD_FAILED",
            "yt-dlp produced no audio file.",
            status_code=status.HTTP_502_BAD_GATEWAY,
        )
    return output_path, {"duration_seconds": reported_duration}


def _resolve_youtube_search(ref: str) -> str | None:
    """Resolve a bare search term to a video id so the cache can be consulted first."""
    result = _run_yt_dlp(
        ["--no-playlist", "--skip-download", "--print", "id", f"ytsearch1:{ref.strip()}"]
    )
    if result.returncode != 0:
        return None
    lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    return lines[0] if lines and _YOUTUBE_ID_PATTERN.match(lines[0]) else None


def fetch_youtube(
    ref: str,
    cache_dir: Path,
    *,
    cookies_from_browser: bool = False,
) -> Path:
    """Fetch a reference audio file from YouTube using the host yt-dlp binary."""
    video_id = _youtube_video_id(ref)
    download_ref = ref
    if video_id is None and "://" not in ref and not ref.strip().startswith("ytsearch"):
        resolved = _resolve_youtube_search(ref)
        if resolved is not None:
            video_id = resolved
            download_ref = f"https://www.youtube.com/watch?v={resolved}"
    if video_id is not None:
        cached = _cache_path(cache_dir, video_id)
        if cached.exists() and cached.stat().st_size > 0:
            return cached

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tuneforge-ytdlp-") as raw_tmp:
        tmp_dir = Path(raw_tmp)
        downloaded, _info = _download_youtube_audio(
            download_ref, tmp_dir, cookies_from_browser=cookies_from_browser
        )
        key = video_id or downloaded.stem
        destination = _cache_path(cache_dir, key)
        temp_target = destination.with_name(f".{destination.name}.partial")
        try:
            _convert_to_wav(downloaded, temp_target)
            probe = _probe_audio(temp_target)
            if not probe.get("sample_rate") or not probe.get("channels"):
                raise SourceFetchError(
                    "SOURCE_AUDIO_CONVERSION_FAILED",
                    "Converted wav has no audio stream.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                )
            temp_target.replace(destination)
        except BaseException:
            temp_target.unlink(missing_ok=True)
            raise
        return destination


def _subsonic_auth_params(username: str, password: str, salt: str) -> dict[str, str]:
    token = hashlib.md5(f"{password}{salt}".encode()).hexdigest()
    return {
        "u": username,
        "t": token,
        "s": salt,
        "v": SUBSONIC_API_VERSION,
        "c": SUBSONIC_CLIENT_NAME,
        "f": "json",
    }


def _subsonic_get(
    client: httpx.Client,
    base_url: str,
    path: str,
    params: dict[str, str],
) -> httpx.Response:
    response = client.get(
        f"{base_url.rstrip('/')}/rest/{path}",
        params=params,
        timeout=60.0,
        follow_redirects=True,
    )
    if response.status_code in (405, 401, 403, 404) and base_url.rstrip("/").endswith("/rest"):
        response = client.get(
            f"{base_url.rstrip('/')}/{path}",
            params=params,
            timeout=60.0,
            follow_redirects=True,
        )
    if response.status_code in (401, 403):
        raise NavidromeAuthError(response.status_code)
    return response


def _subsonic_search_track_id(client: httpx.Client, base_url: str, params: dict[str, str], ref: str) -> str:
    query = {**params, "query": ref, "songCount": "1", "albumCount": "0", "artistCount": "0"}
    response = _subsonic_get(client, base_url, "search3", query)
    payload = _subsonic_json(response)
    songs = (payload.get("searchResult3") or {}).get("song") or []
    if not songs:
        raise NavidromeTrackUnavailableError(f"No Navidrome track matched: {ref}")
    return str(songs[0]["id"])


def _looks_like_track_id(ref: str) -> bool:
    # Subsonic track ids are opaque tokens (Navidrome uses 32-char hex).
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{8,}", ref))


def _subsonic_json(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise SourceFetchError(
            "SOURCE_NAVIDROME_INVALID_RESPONSE",
            "Navidrome returned a non-JSON response.",
            status_code=status.HTTP_502_BAD_GATEWAY,
        ) from exc
    body = payload.get("subsonic-response") or payload
    if body.get("status") != "ok":
        error = body.get("error") or {}
        message = error.get("message") or "Navidrome returned an error."
        raise SourceFetchError(
            "SOURCE_NAVIDROME_ERROR",
            str(message),
            status_code=status.HTTP_502_BAD_GATEWAY,
            details={"subsonic_error": error},
        )
    return body


def fetch_navidrome(
    ref: str,
    *,
    base_url: str,
    username: str,
    password: str,
    cache_dir: Path,
) -> Path:
    """Fetch a reference track from a Navidrome/Subsonic library by id or search string."""
    if not base_url.strip():
        raise SourceFetchError(
            "SOURCE_NAS_NOT_CONFIGURED",
            "Navidrome base URL is not configured.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    if not username or not password:
        raise SourceFetchError(
            "SOURCE_NAS_NOT_CONFIGURED",
            "Navidrome credentials are not configured (NAVIDROME_USER / NAVIDROME_PASSWORD).",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    auth = _subsonic_auth_params(username, password, os.urandom(8).hex())

    track_id = ref.strip()
    if not track_id:
        raise SourceFetchError(
            "INVALID_REQUEST",
            "A track id or search string is required.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    cached = _cache_path(cache_dir, track_id)
    if cached.exists() and cached.stat().st_size > 0:
        return cached

    with httpx.Client() as client:
        if not _looks_like_track_id(track_id):
            track_id = _subsonic_search_track_id(client, base_url, auth, ref)
        get_song = _subsonic_get(client, base_url, "getSong", {**auth, "id": track_id})
        payload = _subsonic_json(get_song)
        song = payload.get("song") or {}
        if not song:
            raise NavidromeTrackUnavailableError(f"Navidrome track is unavailable: {track_id}")
        response = _subsonic_get(client, base_url, "stream", {**auth, "id": track_id})

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tuneforge-nas-") as raw_tmp:
        tmp_dir = Path(raw_tmp)
        downloaded = tmp_dir / f"{track_id}.src"
        with downloaded.open("wb") as handle:
            for chunk in response.iter_bytes():
                handle.write(chunk)
        if downloaded.stat().st_size <= 0:
            raise SourceFetchError(
                "SOURCE_NAVIDROME_TRACK_UNAVAILABLE",
                "Navidrome returned an empty audio stream for the requested track.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        _probe_audio(downloaded)
        destination = _cache_path(cache_dir, track_id)
        temp_target = destination.with_name(f".{destination.name}.partial")
        try:
            _convert_to_wav(downloaded, temp_target)
            temp_target.replace(destination)
        except BaseException:
            temp_target.unlink(missing_ok=True)
            raise
        return destination


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m app.services.source_fetch")
    subparsers = parser.add_subparsers(dest="source", required=True)

    youtube = subparsers.add_parser("youtube", help="Fetch from YouTube with yt-dlp.")
    youtube.add_argument("ref", help="YouTube URL or search term.")
    youtube.add_argument("--out", required=True, type=Path, help="Cache directory for fetched wavs.")
    youtube.add_argument(
        "--cookies-from-browser",
        action="store_true",
        help="Retry with --cookies-from-browser chrome on the bot check.",
    )

    navidrome = subparsers.add_parser("navidrome", help="Fetch from a Navidrome/Subsonic library.")
    navidrome.add_argument("ref", help="Subsonic track id or search string.")
    navidrome.add_argument("--base-url", required=True, help="Navidrome base URL, e.g. http://host:4533")
    navidrome.add_argument("--out", required=True, type=Path, help="Cache directory for fetched wavs.")

    args = parser.parse_args(argv)
    if args.source == "youtube":
        path = fetch_youtube(
            args.ref,
            args.out,
            cookies_from_browser=args.cookies_from_browser,
        )
    else:
        username = os.environ.get("NAVIDROME_USER", "")
        password = os.environ.get("NAVIDROME_PASSWORD", "")
        path = fetch_navidrome(
            args.ref,
            base_url=args.base_url,
            username=username,
            password=password,
            cache_dir=args.out,
        )
    probe = _probe_audio(path)
    duration = probe.get("duration_seconds")
    print(f"{path}")
    print(f"duration_seconds={duration if duration is not None else 'unknown'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
