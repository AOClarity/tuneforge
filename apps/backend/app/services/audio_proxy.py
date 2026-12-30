from __future__ import annotations

import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Any, Final

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.dependency_diagnostics import missing_host_tool_error
from app.engines.audio_encoding import validate_audio_file
from app.errors import AppError
from app.models import Artifact
from app.services.artifacts import refresh_artifact_file_metadata, register_artifact
from app.services.paths import artifact_storage_key, project_previews_dir
from app.services.stem_models import DURABLE_AUDIO_ARTIFACT_TYPES
from app.utils.hashing import file_sha256

PREVIEW_AUDIO_ARTIFACT_TYPE: Final = "preview_audio"
PREVIEW_PROXY_FORMAT: Final = "m4a"
_PREVIEW_GENERATED_BY: Final = "audio_proxy"
_PREVIEW_TRANSCODE_TIMEOUT_SECONDS: Final = 900.0

_PROXYABLE_AUDIO_FORMATS: Final = frozenset(
    {"aac", "flac", "m4a", "mkv", "mov", "mp3", "mp4", "ogg", "opus", "wav", "webm"}
)
_SAFE_FORMAT_TOKEN = re.compile(r"[^a-z0-9]+")

# Per-target locks so simultaneous stream requests converge on one ffmpeg pass.
# The backend is single-process by design, so in-process locks are sufficient;
# the file is staged beside its final location and moved in with os.replace.
_PROXY_LOCKS: dict[str, threading.Lock] = {}
_PROXY_LOCKS_GUARD = threading.Lock()


def _proxy_lock(target: str) -> threading.Lock:
    with _PROXY_LOCKS_GUARD:
        lock = _PROXY_LOCKS.get(target)
        if lock is None:
            lock = threading.Lock()
            _PROXY_LOCKS[target] = lock
        return lock


def preview_proxy_enabled(settings: Settings) -> bool:
    """``preview_format == "wav"`` means "no proxy": stream lossless originals."""
    return settings.preview_format == PREVIEW_PROXY_FORMAT


def is_proxyable_audio(artifact: Artifact) -> bool:
    if artifact.type == PREVIEW_AUDIO_ARTIFACT_TYPE:
        return False
    if artifact.type in DURABLE_AUDIO_ARTIFACT_TYPES:
        return True
    return artifact.format.lower() in _PROXYABLE_AUDIO_FORMATS


def proxy_cache_key(artifact: Artifact, settings: Settings) -> str:
    return f"preview_audio:{artifact.id}:{PREVIEW_PROXY_FORMAT}:{settings.preview_bitrate}"


def proxy_path_for(artifact: Artifact, settings: Settings) -> Path:
    """Deterministic name from the parent artifact id, format, and bitrate."""
    format_token = _SAFE_FORMAT_TOKEN.sub("", artifact.format.lower())[:8] or "audio"
    stem = f"preview-{artifact_storage_key(artifact.id)}-{format_token}-{settings.preview_bitrate}"
    return project_previews_dir(artifact.project_id) / f"{stem}.{PREVIEW_PROXY_FORMAT}"


def proxy_metadata(artifact: Artifact, settings: Settings) -> dict[str, Any]:
    return {
        "parent_artifact_id": artifact.id,
        "bitrate": settings.preview_bitrate,
        "parent_content_sha256": artifact.content_sha256,
    }


def _proxy_is_current(proxy: Artifact, artifact: Artifact, settings: Settings) -> bool:
    if proxy.metadata_json.get("parent_artifact_id") != artifact.id:
        return False
    if proxy.metadata_json.get("bitrate") != settings.preview_bitrate:
        return False
    # A re-rendered stem rewrites the parent artifact in place with a new
    # content_sha256; a proxy built from the old bytes must not be served.
    if proxy.metadata_json.get("parent_content_sha256") != artifact.content_sha256:
        return False
    path = Path(proxy.path)
    if not path.is_file():
        return False
    digest = file_sha256(path)
    return digest is not None and digest == proxy.content_sha256


def _find_current_proxy(session: Session, artifact: Artifact, settings: Settings) -> Artifact | None:
    stmt = select(Artifact).where(Artifact.cache_key == proxy_cache_key(artifact, settings))
    proxy = session.scalar(stmt)
    if proxy is None:
        return None
    if _proxy_is_current(proxy, artifact, settings):
        return proxy
    # Row exists (file deleted or parent re-rendered): the rebuild below updates
    # this row in place so the proxy artifact id stays stable for clients.
    return None


def transcode_preview_proxy(
    source_path: Path, destination_path: Path, *, bitrate: str, settings: Settings
) -> None:
    """Encode the preview-quality AAC proxy. Mirrors encode_audio's argument style."""
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        settings.ffmpeg_path,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-map",
        "0:a:0",
        "-vn",
        "-c:a",
        "aac",
        "-profile:a",
        "aac_low",
        "-b:a",
        bitrate,
        "-f",
        "mp4",
        str(destination_path),
    ]
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_PREVIEW_TRANSCODE_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as exc:
        raise missing_host_tool_error(
            tool="ffmpeg",
            operation="preview_proxy",
            impact="build the compressed audio preview",
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AppError("PROCESSING_FAILED", "FFmpeg timed out building the audio preview proxy.") from exc
    if completed.returncode != 0:
        raise AppError("PROCESSING_FAILED", "FFmpeg failed to build the audio preview proxy.")
    validate_audio_file(destination_path, PREVIEW_PROXY_FORMAT, require_suffix=False)


def ensure_audio_proxy(session: Session, artifact: Artifact, settings: Settings) -> Artifact | None:
    """Return the compressed proxy for ``artifact``, transcoding it on first use.

    Returns ``None`` when no proxy applies: ``preview_format`` is ``wav``
    (lossless-only), the artifact is not audio, or it already is a proxy.
    The parent artifact is never mutated or deleted.
    """
    if not preview_proxy_enabled(settings) or not is_proxyable_audio(artifact):
        return None
    parent_path = Path(artifact.path)
    if not parent_path.is_file():
        raise AppError("ARTIFACT_NOT_FOUND", "Artifact file no longer exists.", status_code=404)

    cache_key = proxy_cache_key(artifact, settings)
    proxy_path = proxy_path_for(artifact, settings)
    with _proxy_lock(str(proxy_path)):
        existing = _find_current_proxy(session, artifact, settings)
        if existing is not None:
            return existing

        staging_path = proxy_path.with_name(f".{proxy_path.name}.part")
        proxy_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            transcode_preview_proxy(parent_path, staging_path, bitrate=settings.preview_bitrate, settings=settings)
            os.replace(staging_path, proxy_path)
        except Exception:
            staging_path.unlink(missing_ok=True)
            raise

        metadata = proxy_metadata(artifact, settings)
        stale_row = session.scalar(select(Artifact).where(Artifact.cache_key == cache_key))
        if stale_row is not None:
            refresh_artifact_file_metadata(stale_row, proxy_path)
            stale_row.metadata_json = metadata
            proxy = stale_row
        else:
            proxy = register_artifact(
                session,
                project_id=artifact.project_id,
                artifact_type=PREVIEW_AUDIO_ARTIFACT_TYPE,
                artifact_format=PREVIEW_PROXY_FORMAT,
                path=proxy_path,
                metadata=metadata,
                cache_key=cache_key,
                generated_by=_PREVIEW_GENERATED_BY,
            )
        # Commit inside the lock: a second request only re-checks after this
        # row and file are visible, so concurrent callers never race the cache.
        session.commit()
        return proxy
