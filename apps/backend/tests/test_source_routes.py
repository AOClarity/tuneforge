from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select

from app.db import SessionLocal
from app.models import Job
from app.services.source_fetch import YouTubeBotCheckError


def _enqueued_job_ids(client) -> list[str]:
    enqueued_ids: list[str] = []
    client.app.state.job_runner.enqueue = enqueued_ids.append
    return enqueued_ids


def test_youtube_source_creates_project_and_enqueues_jobs(
    client,
    sample_audio_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Path]] = []

    def fake_fetch_youtube(ref: str, cache_dir: Path, *, cookies_from_browser: bool = False) -> Path:
        calls.append((ref, cache_dir))
        assert cookies_from_browser is False
        return sample_audio_file

    monkeypatch.setattr("app.api.routes.sources.fetch_youtube", fake_fetch_youtube)
    enqueued_ids = _enqueued_job_ids(client)

    response = client.post(
        "/api/v1/sources/youtube",
        json={"ref": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "display_name": "YouTube Track"},
    )

    assert response.status_code == 200
    project = response.json()["project"]
    assert project["display_name"] == "YouTube Track"
    assert calls == [("https://www.youtube.com/watch?v=dQw4w9WgXcQ", calls[0][1])]
    assert calls[0][1].name == "source-fetch"

    with SessionLocal() as session:
        job_types = {
            job.id: job.type
            for job in session.scalars(select(Job).where(Job.project_id == project["id"]))
        }
    assert [job_types[job_id] for job_id in enqueued_ids][:4] == [
        "analyze",
        "stems",
        "chords",
        "lyrics",
    ]
    assert set(job_types.values()) >= {"analyze", "stems", "chords", "lyrics"}


def test_navidrome_source_creates_project_with_fetched_path(
    client,
    sample_audio_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    from app.config import get_settings

    monkeypatch.setenv("TUNEFORGE_NAVIDROME_URL", "http://navidrome.local:4533")
    monkeypatch.setenv("TUNEFORGE_NAVIDROME_USER", "alice")
    monkeypatch.setenv("TUNEFORGE_NAVIDROME_PASSWORD", "secret")
    get_settings.cache_clear()

    def fake_fetch_navidrome(
        ref: str,
        *,
        base_url: str,
        username: str,
        password: str,
        cache_dir: Path,
    ) -> Path:
        captured.update(
            ref=ref,
            base_url=base_url,
            username=username,
            password=password,
            cache_dir=cache_dir,
        )
        return sample_audio_file

    monkeypatch.setattr("app.api.routes.sources.fetch_navidrome", fake_fetch_navidrome)
    _enqueued_job_ids(client)

    response = client.post("/api/v1/sources/navidrome", json={"ref": "track-12345678"})

    assert response.status_code == 200
    project = response.json()["project"]
    assert captured["ref"] == "track-12345678"
    assert captured["base_url"] == "http://navidrome.local:4533"
    assert captured["username"] == "alice"
    assert captured["password"] == "secret"
    assert Path(str(captured["cache_dir"])).name == "source-fetch"
    assert project["display_name"] == "fixture"
    assert get_settings().navidrome_url == "http://navidrome.local:4533"


def test_navidrome_status_reports_configured(
    client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.config import get_settings

    monkeypatch.setenv("TUNEFORGE_NAVIDROME_URL", "http://navidrome.local:4533")
    monkeypatch.setenv("TUNEFORGE_NAVIDROME_USER", "alice")
    monkeypatch.setenv("TUNEFORGE_NAVIDROME_PASSWORD", "secret")
    get_settings.cache_clear()

    response = client.get("/api/v1/sources/navidrome/status")

    assert response.status_code == 200
    assert response.json() == {"configured": True}


def test_navidrome_status_reports_not_configured(
    client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.config import get_settings

    for name in (
        "TUNEFORGE_NAVIDROME_URL",
        "TUNEFORGE_NAVIDROME_USER",
        "TUNEFORGE_NAVIDROME_PASSWORD",
        "NAVIDROME_URL",
        "NAVIDROME_USER",
        "NAVIDROME_PASSWORD",
    ):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()

    response = client.get("/api/v1/sources/navidrome/status")

    assert response.status_code == 200
    assert response.json() == {"configured": False}


def test_source_fetch_error_propagates_with_status_code(
    client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fetch_youtube(ref: str, cache_dir: Path, *, cookies_from_browser: bool = False) -> Path:
        raise YouTubeBotCheckError("YouTube refused the request with a bot challenge.")

    monkeypatch.setattr("app.api.routes.sources.fetch_youtube", fake_fetch_youtube)

    response = client.post("/api/v1/sources/youtube", json={"ref": "ytsearch1:test song"})

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "SOURCE_YOUTUBE_BOT_CHECK"
    assert error["message"] == "YouTube refused the request with a bot challenge."


def test_navidrome_unconfigured_source_returns_not_configured_error(
    client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.config import get_settings

    for name in (
        "TUNEFORGE_NAVIDROME_URL",
        "TUNEFORGE_NAVIDROME_USER",
        "TUNEFORGE_NAVIDROME_PASSWORD",
        "NAVIDROME_URL",
        "NAVIDROME_USER",
        "NAVIDROME_PASSWORD",
    ):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()

    response = client.post("/api/v1/sources/navidrome", json={"ref": "track-12345678"})

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "SOURCE_NAS_NOT_CONFIGURED"


def test_source_models_accept_import_options(client, sample_audio_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch_youtube(ref: str, cache_dir: Path, *, cookies_from_browser: bool = False) -> Path:
        return sample_audio_file

    monkeypatch.setattr("app.api.routes.sources.fetch_youtube", fake_fetch_youtube)
    _enqueued_job_ids(client)

    response = client.post(
        "/api/v1/sources/youtube",
        json={
            "ref": "abc12345678",
            "output_format": "flac",
            "stem_model": "htdemucs_ft",
            "beat_backend": "built-in",
        },
    )

    assert response.status_code == 200
    assert response.json()["project"]["display_name"] == "fixture"


def test_source_import_accepts_bs_roformer_sw(
    client, sample_audio_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_fetch_youtube(ref: str, cache_dir: Path, *, cookies_from_browser: bool = False) -> Path:
        return sample_audio_file

    monkeypatch.setattr("app.api.routes.sources.fetch_youtube", fake_fetch_youtube)
    enqueued_ids = _enqueued_job_ids(client)

    response = client.post(
        "/api/v1/sources/youtube",
        json={
            "ref": "abc12345678",
            "output_format": "flac",
            "stem_model": "bs_roformer_sw",
            "beat_backend": "built-in",
        },
    )

    assert response.status_code == 200
    project_id = response.json()["project"]["id"]
    with SessionLocal() as session:
        stem_jobs = list(
            session.scalars(select(Job).where(Job.project_id == project_id, Job.type == "stems"))
        )
    assert [job.payload_json["stem_model"] for job in stem_jobs] == ["bs_roformer_sw"]
    assert [job.payload_json["stem_model_label"] for job in stem_jobs] == ["BS-Roformer SW (6 stems)"]
    assert enqueued_ids


def test_source_records_invalid_ref_validation(client, monkeypatch: pytest.MonkeyPatch) -> None:
    response = client.post("/api/v1/sources/youtube", json={"ref": "   "})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"

