from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.routes.projects import _resolve_import_chord_backend
from app.config import Settings, get_settings
from app.dependencies import get_db, get_job_runner
from app.schemas import (
    AnalysisRequest,
    ChordRequest,
    ErrorResponse,
    LyricsGenerateRequest,
    ProjectResponse,
    ProjectSchema,
    SourceImportRequest,
    SourceServiceStatusResponse,
    StemRequest,
)
from app.services.projects import import_project
from app.services.source_fetch import fetch_navidrome, fetch_youtube
from app.services.stem_models import DEFAULT_STEM_MODEL_ID, resolve_stem_model
from app.services.stems import resolve_stem_source_artifact

router = APIRouter(prefix="/sources", tags=["sources"])

SOURCE_CACHE_DIR_NAME = "source-fetch"


def _source_cache_dir(settings: Settings) -> Path:
    return settings.cache_root / SOURCE_CACHE_DIR_NAME


def _create_project_from_fetched_source(
    session: Session,
    runner,
    *,
    source_path: Path,
    payload: SourceImportRequest,
    settings: Settings,
) -> ProjectResponse:
    project = import_project(
        session,
        source_path=str(source_path),
        copy_into_project=True,
        display_name=payload.display_name,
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
    source_path = fetch_youtube(payload.ref, _source_cache_dir(settings))
    return _create_project_from_fetched_source(
        session,
        runner,
        source_path=source_path,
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
    source_path = fetch_navidrome(
        payload.ref,
        base_url=settings.navidrome_url,
        username=settings.navidrome_user,
        password=settings.navidrome_password,
        cache_dir=_source_cache_dir(settings),
    )
    return _create_project_from_fetched_source(
        session,
        runner,
        source_path=source_path,
        payload=payload,
        settings=settings,
    )


@router.get("/navidrome/status", response_model=SourceServiceStatusResponse)
def navidrome_status() -> SourceServiceStatusResponse:
    settings = get_settings()
    configured = bool(
        settings.navidrome_url.strip()
        and settings.navidrome_user
        and settings.navidrome_password
    )
    return SourceServiceStatusResponse(configured=configured)
