from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.routes.projects import _resolve_import_chord_backend
from app.config import Settings, get_settings
from app.dependencies import get_db, get_job_runner
from app.errors import AppError
from app.models import Project
from app.schemas import (
    AnalysisRequest,
    ChordRequest,
    ErrorResponse,
    LyricsGenerateRequest,
    ProjectResponse,
    ProjectSchema,
    SourceImportRequest,
    SourcePreviewResponse,
    SourceSearchResponse,
    SourceServiceStatusResponse,
    SourceTrackSchema,
    StemRequest,
)
from app.services.projects import import_project
from app.services.source_fetch import (
    FetchedSource,
    NavidromeUnreachableError,
    fetch_navidrome,
    fetch_youtube,
    navidrome_is_configured,
    preview_youtube,
    search_navidrome,
    source_cache_path,
)
from app.services.stem_models import DEFAULT_STEM_MODEL_ID, resolve_stem_model
from app.services.stems import resolve_stem_source_artifact

router = APIRouter(prefix="/sources", tags=["sources"])

SOURCE_CACHE_DIR_NAME = "source-fetch"
NAVIDROME_SEARCH_DEFAULT_LIMIT = 10
NAVIDROME_SEARCH_MAX_LIMIT = 25


def _source_cache_dir(settings: Settings) -> Path:
    return settings.cache_root / SOURCE_CACHE_DIR_NAME


def _create_project_from_fetched_source(
    session: Session,
    runner,
    *,
    source: FetchedSource,
    payload: SourceImportRequest,
    settings: Settings,
) -> ProjectResponse:
    project = import_project(
        session,
        source_path=str(source.path),
        copy_into_project=True,
        # An explicit caller name always wins; otherwise use the resolved
        # "Artist - Title" so the library never shows a raw source id.
        display_name=payload.display_name or source.suggested_display_name,
        output_format=payload.output_format,
    )
    analyze_job = runner.create_job(
        session,
        project_id=project.id,
        job_type="analyze",
        payload=AnalysisRequest(
            include_tempo=False,
            force=False,
            beat_backend=payload.beat_backend,
        ).model_dump(),
    )
    selected_chord_backend, chord_backend_fallback_from = _resolve_import_chord_backend(
        payload.chord_backend,
        payload.chord_backend_fallback_from,
    )
    source_artifact = resolve_stem_source_artifact(session, project=project, source_artifact_id=None)
    selected_stem_model = resolve_stem_model(payload.stem_model, require_available=False)
    stem_job = runner.create_job(
        session,
        project_id=project.id,
        job_type="stems",
        payload={
            **StemRequest(
                mode="stems",
                stem_model=selected_stem_model.id,
                output_format=payload.output_format,
                force=False,
                source_artifact_id=source_artifact.id,
                chord_backend=selected_chord_backend.id,
                chord_backend_fallback_from=chord_backend_fallback_from,
                overwrite_chord_edits=False,
            ).model_dump(),
            "stem_model_label": selected_stem_model.label,
        },
    )
    chords_job = runner.create_job(
        session,
        project_id=project.id,
        job_type="chords",
        payload={
            **ChordRequest(
                backend=selected_chord_backend.id,
                backend_fallback_from=chord_backend_fallback_from,
                force=False,
            ).model_dump(),
            "chord_backend": selected_chord_backend.id,
            "chord_source": "source",
        },
    )
    lyrics_job = runner.create_job(
        session,
        project_id=project.id,
        job_type="lyrics",
        payload=LyricsGenerateRequest(force=False).model_dump(),
    )
    sections_job = runner.create_job(
        session, project_id=project.id, job_type="sections", payload={},
    ) if selected_stem_model.id == DEFAULT_STEM_MODEL_ID and settings.runtime_platform not in {
        "android", "ios", "mobile"
    } else None
    session.commit()
    session.refresh(project)
    runner.enqueue(analyze_job.id)
    runner.enqueue(stem_job.id)
    runner.enqueue(chords_job.id)
    runner.enqueue(lyrics_job.id)
    if sections_job is not None:
        runner.enqueue(sections_job.id)
    return ProjectResponse(project=ProjectSchema.model_validate(project))


@router.post(
    "/youtube",
    response_model=ProjectResponse,
    responses={
        409: {"model": ErrorResponse, "description": "Duplicate project source."},
        502: {"model": ErrorResponse, "description": "The source could not be fetched."},
    },
)
def import_from_youtube(
    payload: SourceImportRequest,
    session: Session = Depends(get_db),
    runner=Depends(get_job_runner),
) -> ProjectResponse:
    settings = get_settings()
    source = fetch_youtube(payload.ref, _source_cache_dir(settings))
    return _create_project_from_fetched_source(
        session,
        runner,
        source=source,
        payload=payload,
        settings=settings,
    )


@router.post(
    "/navidrome",
    response_model=ProjectResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Navidrome is not configured."},
        409: {"model": ErrorResponse, "description": "Duplicate project source."},
        502: {"model": ErrorResponse, "description": "The source could not be fetched."},
    },
)
def import_from_navidrome(
    payload: SourceImportRequest,
    session: Session = Depends(get_db),
    runner=Depends(get_job_runner),
) -> ProjectResponse:
    settings = get_settings()
    source = fetch_navidrome(
        payload.ref,
        base_url=settings.navidrome_url,
        username=settings.navidrome_user,
        password=settings.navidrome_password,
        cache_dir=_source_cache_dir(settings),
    )
    return _create_project_from_fetched_source(
        session,
        runner,
        source=source,
        payload=payload,
        settings=settings,
    )


@router.get("/navidrome/status", response_model=SourceServiceStatusResponse)
def navidrome_status() -> SourceServiceStatusResponse:
    settings = get_settings()
    configured = navidrome_is_configured(
        base_url=settings.navidrome_url,
        username=settings.navidrome_user,
        password=settings.navidrome_password,
    )
    return SourceServiceStatusResponse(configured=configured)


def _imported_track_ids(session: Session, cache_dir: Path, track_ids: list[str]) -> set[str]:
    """Which search hits already have a project.

    Cheapest correct check: `import_project` records the cached wav as the project's
    `source_path`, so one indexed `source_path` lookup answers "already imported"
    without touching the NAS or scanning artifact rows. Both the raw and resolved
    path are compared because the import resolves symlinks in the data root.
    """
    if not track_ids:
        return set()
    variants: dict[str, list[str]] = {}
    for track_id in track_ids:
        raw = source_cache_path(cache_dir, track_id)
        try:
            resolved = str(raw.resolve())
        except OSError:  # pragma: no cover - defensive
            resolved = str(raw)
        variants[track_id] = sorted({str(raw), resolved})
    stored = set(
        session.scalars(
            select(Project.source_path).where(
                Project.source_path.in_([path for paths in variants.values() for path in paths])
            )
        )
    )
    return {
        track_id
        for track_id, paths in variants.items()
        if any(path in stored for path in paths)
    }


@router.get(
    "/navidrome/search",
    response_model=SourceSearchResponse,
    responses={
        400: {"model": ErrorResponse, "description": "The search query is blank."},
        502: {"model": ErrorResponse, "description": "Navidrome returned an error."},
    },
)
def navidrome_search(
    q: str = Query("", description="Search term."),
    limit: int = Query(NAVIDROME_SEARCH_DEFAULT_LIMIT, ge=1, le=NAVIDROME_SEARCH_MAX_LIMIT),
    session: Session = Depends(get_db),
) -> SourceSearchResponse:
    settings = get_settings()
    query = q.strip()
    if not query:
        raise AppError(
            "INVALID_REQUEST",
            "A search query is required.",
            status_code=400,
        )
    base_url = settings.navidrome_url
    username = settings.navidrome_user
    password = settings.navidrome_password
    if not navidrome_is_configured(base_url=base_url, username=username, password=password):
        return SourceSearchResponse(query=query, configured=False, available=False, tracks=[])
    cache_dir = _source_cache_dir(settings)
    try:
        tracks = search_navidrome(
            query,
            base_url=base_url,
            username=username,
            password=password,
            limit=limit,
        )
    except NavidromeUnreachableError:
        # The picker distinguishes "configured but unreachable" from "no matches".
        return SourceSearchResponse(query=query, configured=True, available=False, tracks=[])
    imported = _imported_track_ids(session, cache_dir, [str(track["id"]) for track in tracks])
    return SourceSearchResponse(
        query=query,
        configured=True,
        available=True,
        tracks=[
            SourceTrackSchema(
                id=str(track["id"]),
                title=track["title"],
                artist=track["artist"],
                album=track["album"],
                duration_seconds=track["duration_seconds"],
                imported=track["id"] in imported,
            )
            for track in tracks
            if track["id"]
        ],
    )


@router.get(
    "/youtube/preview",
    response_model=SourcePreviewResponse,
    responses={
        400: {"model": ErrorResponse, "description": "The source reference is blank."},
        502: {"model": ErrorResponse, "description": "The reference could not be resolved."},
    },
)
def youtube_preview(
    ref: str = Query("", description="YouTube URL, video id, or search term."),
) -> SourcePreviewResponse:
    settings = get_settings()
    reference = ref.strip()
    if not reference:
        raise AppError(
            "INVALID_REQUEST",
            "A YouTube URL, video id, or search term is required.",
            status_code=400,
        )
    preview = preview_youtube(reference, _source_cache_dir(settings))
    return SourcePreviewResponse(
        ref=reference,
        source_kind=preview.source_kind,
        resolved_id=preview.resolved_id,
        title=preview.title,
        artist=preview.artist,
        album=preview.album,
        duration_seconds=preview.duration_seconds,
        cached=preview.cached,
        suggested_display_name=preview.suggested_display_name,
    )
