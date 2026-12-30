from __future__ import annotations

import hashlib
import os
from email.utils import formatdate, parsedate_to_datetime
from pathlib import Path

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import get_settings
from app.dependencies import get_db
from app.errors import AppError
from app.models import Artifact
from app.schemas import ArtifactProxySchema
from app.services.audio_proxy import (
    ensure_audio_proxy,
    is_proxyable_audio,
    preview_proxy_enabled,
)

router = APIRouter(prefix="/artifacts", tags=["artifacts"])

AUDIO_MEDIA_TYPES = {
    "aac": "audio/aac",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "mka": "audio/x-matroska",
    "mkv": "video/x-matroska",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "wav": "audio/wav",
    "webm": "audio/webm",
}

# Artifact ids are random tokens, and some services rewrite the file behind an
# existing id in place (stem re-render via refresh_artifact_file_metadata, vocal
# format conversion), so bytes cannot be pinned to an id: the client must
# revalidate. Starlette 1.6 FileResponse emits a mtime+size ETag but ignores
# If-None-Match entirely, so every playback re-downloaded the whole stem.
ARTIFACT_CACHE_CONTROL = "private, max-age=0, must-revalidate"


def _validators_for(stat_result: os.stat_result) -> tuple[str, str]:
    """Mirror Starlette's stat-derived validators so both agree on one value."""
    etag_base = f"{stat_result.st_mtime}-{stat_result.st_size}"
    etag = f'"{hashlib.md5(etag_base.encode(), usedforsecurity=False).hexdigest()}"'
    return etag, formatdate(stat_result.st_mtime, usegmt=True)


def _etag_matches(header_value: str, etag: str) -> bool:
    if header_value.strip() == "*":
        return True
    for candidate in header_value.split(","):
        if candidate.strip().removeprefix("W/") == etag.removeprefix("W/"):
            return True
    return False


def _if_modified_since_matches(header_value: str, last_modified: str) -> bool:
    try:
        requested = parsedate_to_datetime(header_value)
        current = parsedate_to_datetime(last_modified)
    except (TypeError, ValueError):
        return False
    if requested is None or current is None:
        return False
    return current.replace(microsecond=0) <= requested


@router.get("/{artifact_id}/stream")
def stream_artifact(
    artifact_id: str,
    request: Request,
    variant: str | None = None,
    session: Session = Depends(get_db),
) -> Response:
    artifact = session.get(Artifact, artifact_id)
    if artifact is None:
        raise AppError("ARTIFACT_NOT_FOUND", "Artifact not found.", status_code=404)
    settings = get_settings()
    delivery = artifact
    if variant is not None:
        if variant != "preview":
            raise AppError(
                "INVALID_REQUEST",
                f"Unsupported stream variant {variant!r}; the only supported variant is 'preview'.",
                status_code=422,
                details={"variant": variant, "supported": ["preview"]},
            )
        # ``preview_format == "wav"`` and non-audio artifacts keep streaming the
        # original bytes: no transcode, no proxy artifact.
        proxy = ensure_audio_proxy(session, artifact, settings)
        if proxy is not None:
            delivery = proxy
    path = Path(delivery.path)
    if not path.exists():
        raise AppError("ARTIFACT_NOT_FOUND", "Artifact file no longer exists.", status_code=404)
    media_type = AUDIO_MEDIA_TYPES.get(delivery.format.lower(), f"audio/{delivery.format}")
    etag, last_modified = _validators_for(path.stat())
    headers = {
        "etag": etag,
        "last-modified": last_modified,
        "cache-control": ARTIFACT_CACHE_CONTROL,
    }
    # RFC 9110 §6: If-None-Match wins over If-Modified-Since when both are sent.
    if_none_match = request.headers.get("if-none-match")
    if if_none_match and _etag_matches(if_none_match, etag):
        return Response(status_code=304, headers=headers)
    if_modified_since = request.headers.get("if-modified-since")
    if not if_none_match and if_modified_since:
        if _if_modified_since_matches(if_modified_since, last_modified):
            return Response(status_code=304, headers=headers)
    # "inline" keeps the response eligible for the webview's HTTP cache;
    # "attachment" (FileResponse's default when a filename is set) is treated as
    # a download and browsers decline to reuse it across plays.
    return FileResponse(
        path=path,
        media_type=media_type,
        filename=path.name,
        content_disposition_type="inline",
        headers=headers,
    )


@router.get("/{artifact_id}/proxy", response_model=ArtifactProxySchema)
def artifact_proxy(
    artifact_id: str,
    session: Session = Depends(get_db),
) -> ArtifactProxySchema:
    artifact = session.get(Artifact, artifact_id)
    if artifact is None:
        raise AppError("ARTIFACT_NOT_FOUND", "Artifact not found.", status_code=404)
    settings = get_settings()
    enabled = preview_proxy_enabled(settings) and is_proxyable_audio(artifact)
    proxy = ensure_audio_proxy(session, artifact, settings) if enabled else None
    return ArtifactProxySchema(
        parent_artifact_id=artifact.id,
        preview_format=settings.preview_format,
        proxy_enabled=enabled,
        bitrate=settings.preview_bitrate,
        available=proxy is not None,
        proxy_artifact_id=proxy.id if proxy is not None else None,
        proxy_format=proxy.format if proxy is not None else None,
        size_bytes=proxy.size_bytes if proxy is not None else None,
        stream_url=(
            f"{settings.api_prefix}/artifacts/{artifact.id}/stream?variant=preview"
            if proxy is not None
            else None
        ),
    )
