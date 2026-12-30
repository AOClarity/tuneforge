from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select

from app.db import SessionLocal
from app.models import Job
from app.services.source_fetch import FetchedSource, YouTubeBotCheckError


def _fetched_source(path: Path, *, title: str | None = None, artist: str | None = None) -> FetchedSource:
    return FetchedSource(
        path=path,
        title=title,
        artist=artist,
        album=None,
        duration_seconds=None,
        source_kind="youtube",
        source_ref="",
    )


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

    def fake_fetch_youtube(ref: str, cache_dir: Path, *, cookies_from_browser: bool = False) -> FetchedSource:
        calls.append((ref, cache_dir))
        assert cookies_from_browser is False
        return _fetched_source(sample_audio_file)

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
    ) -> FetchedSource:
        captured.update(
            ref=ref,
            base_url=base_url,
            username=username,
            password=password,
            cache_dir=cache_dir,
        )
        return _fetched_source(sample_audio_file)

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
    def fake_fetch_youtube(ref: str, cache_dir: Path, *, cookies_from_browser: bool = False) -> FetchedSource:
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
    def fake_fetch_youtube(ref: str, cache_dir: Path, *, cookies_from_browser: bool = False) -> FetchedSource:
        return _fetched_source(sample_audio_file)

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
    def fake_fetch_youtube(ref: str, cache_dir: Path, *, cookies_from_browser: bool = False) -> FetchedSource:
        return _fetched_source(sample_audio_file)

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



def _configure_navidrome(
    client, monkeypatch: pytest.MonkeyPatch  # noqa: ARG001 - client keeps fixture ordering
) -> None:
    from app.config import get_settings

    monkeypatch.setenv("TUNEFORGE_NAVIDROME_URL", "http://nas.local:4533")
    monkeypatch.setenv("TUNEFORGE_NAVIDROME_USER", "alice")
    monkeypatch.setenv("TUNEFORGE_NAVIDROME_PASSWORD", "secret")
    get_settings.cache_clear()


def test_navidrome_search_returns_normalised_tracks(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_navidrome(client, monkeypatch)

    monkeypatch.setattr(
        "app.api.routes.sources.search_navidrome",
        lambda query, **kwargs: [
            {
                "id": "track0001",
                "title": "Tonight I Might",
                "artist": "KATSEYE",
                "album": "SIS (Soft Is Strong)",
                "duration_seconds": 156.0,
            }
        ],
    )

    response = client.get("/api/v1/sources/navidrome/search", params={"q": "Katseye"})

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "Katseye"
    assert body["configured"] is True
    assert body["available"] is True
    assert body["tracks"] == [
        {
            "id": "track0001",
            "title": "Tonight I Might",
            "artist": "KATSEYE",
            "album": "SIS (Soft Is Strong)",
            "duration_seconds": 156.0,
            "imported": False,
        }
    ]
    assert "secret" not in response.text


def test_navidrome_search_marks_imported_tracks(
    client,
    sample_audio_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_navidrome(client, monkeypatch)
    from app.config import get_settings

    cache_dir = Path(get_settings().cache_root) / "source-fetch"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def fake_fetch_navidrome(ref: str, **kwargs) -> FetchedSource:
        cached = cache_dir / f"{ref}.wav"
        cached.write_bytes(sample_audio_file.read_bytes())
        return FetchedSource(
            path=cached,
            title="Tonight I Might",
            artist="KATSEYE",
            album=None,
            duration_seconds=156.0,
            source_kind="navidrome",
            source_ref=ref,
        )

    monkeypatch.setattr("app.api.routes.sources.fetch_navidrome", fake_fetch_navidrome)
    _enqueued_job_ids(client)

    imported = client.post("/api/v1/sources/navidrome", json={"ref": "track0001"})
    assert imported.status_code == 200

    monkeypatch.setattr(
        "app.api.routes.sources.search_navidrome",
        lambda query, **kwargs: [
            {
                "id": "track0001",
                "title": "Tonight I Might",
                "artist": "KATSEYE",
                "album": None,
                "duration_seconds": 156.0,
            }
        ],
    )

    response = client.get("/api/v1/sources/navidrome/search", params={"q": "Katseye"})

    assert response.status_code == 200
    assert response.json()["tracks"][0]["imported"] is True


def test_navidrome_search_rejects_blank_query(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_navidrome(client, monkeypatch)

    response = client.get("/api/v1/sources/navidrome/search", params={"q": "   "})

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_navidrome_search_reports_unconfigured(client, monkeypatch: pytest.MonkeyPatch) -> None:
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

    def fail_search(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("search must not run when Navidrome is unconfigured")

    monkeypatch.setattr("app.api.routes.sources.search_navidrome", fail_search)

    response = client.get("/api/v1/sources/navidrome/search", params={"q": "Run"})

    assert response.status_code == 200
    assert response.json() == {
        "query": "Run",
        "configured": False,
        "available": False,
        "tracks": [],
    }


def test_youtube_preview_returns_resolved_metadata(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.services.source_fetch import SourcePreview

    monkeypatch.setattr(
        "app.api.routes.sources.preview_youtube",
        lambda ref, cache_dir: SourcePreview(
            source_kind="youtube",
            source_ref=ref,
            resolved_id="o7V0iD8cAaI",
            title="SWIM with Jin (Alternative Rock Remix)",
            artist="BTS",
            album=None,
            duration_seconds=191.0,
            cached=False,
        ),
    )

    response = client.get(
        "/api/v1/sources/youtube/preview",
        params={"ref": "https://www.youtube.com/watch?v=o7V0iD8cAaI"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "ref": "https://www.youtube.com/watch?v=o7V0iD8cAaI",
        "source_kind": "youtube",
        "resolved_id": "o7V0iD8cAaI",
        "title": "SWIM with Jin (Alternative Rock Remix)",
        "artist": "BTS",
        "album": None,
        "duration_seconds": 191.0,
        "cached": False,
        "suggested_display_name": "BTS - SWIM with Jin (Alternative Rock Remix)",
    }


def test_source_import_uses_fetched_metadata_as_display_name(
    client,
    sample_audio_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fetch_navidrome(ref: str, **kwargs) -> FetchedSource:
        return FetchedSource(
            path=sample_audio_file,
            title="Tonight I Might",
            artist="KATSEYE",
            album="SIS (Soft Is Strong)",
            duration_seconds=156.0,
            source_kind="navidrome",
            source_ref=ref,
        )

    monkeypatch.setattr("app.api.routes.sources.fetch_navidrome", fake_fetch_navidrome)
    enqueued_ids = _enqueued_job_ids(client)

    response = client.post("/api/v1/sources/navidrome", json={"ref": "track0001"})

    assert response.status_code == 200
    project = response.json()["project"]
    assert project["display_name"] == "KATSEYE - Tonight I Might"
    with SessionLocal() as session:
        job_types = [
            job.type
            for job in session.scalars(select(Job).where(Job.project_id == project["id"]))
        ]
    assert set(job_types) >= {"analyze", "stems", "chords", "lyrics"}
    assert enqueued_ids


def test_source_import_prefers_explicit_display_name(
    client,
    sample_audio_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fetch_youtube(ref: str, cache_dir: Path, *, cookies_from_browser: bool = False) -> FetchedSource:
        return FetchedSource(
            path=sample_audio_file,
            title="SWIM with Jin",
            artist="BTS",
            album=None,
            duration_seconds=191.0,
            source_kind="youtube",
            source_ref=ref,
        )

    monkeypatch.setattr("app.api.routes.sources.fetch_youtube", fake_fetch_youtube)
    _enqueued_job_ids(client)

    response = client.post(
        "/api/v1/sources/youtube",
        json={"ref": "o7V0iD8cAaI", "display_name": "My Own Name"},
    )

    assert response.status_code == 200
    assert response.json()["project"]["display_name"] == "My Own Name"

def test_navidrome_search_reports_unreachable_without_leaking(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A configured but unreachable NAS is a 200 with `available: false`."""
    from app.services.source_fetch import NavidromeUnreachableError

    _configure_navidrome(client, monkeypatch)

    def raise_unreachable(query: str, **kwargs) -> list[dict[str, object]]:
        raise NavidromeUnreachableError("ConnectError")

    monkeypatch.setattr("app.api.routes.sources.search_navidrome", raise_unreachable)

    response = client.get("/api/v1/sources/navidrome/search", params={"q": "Run"})

    assert response.status_code == 200
    assert response.json() == {
        "query": "Run",
        "configured": True,
        "available": False,
        "tracks": [],
    }
    assert "secret" not in response.text


def test_navidrome_search_caps_limit_and_rejects_oversized_requests(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_navidrome(client, monkeypatch)
    seen: dict[str, object] = {}

    def fake_search(query: str, **kwargs) -> list[dict[str, object]]:
        seen.update(kwargs)
        return []

    monkeypatch.setattr("app.api.routes.sources.search_navidrome", fake_search)

    assert client.get("/api/v1/sources/navidrome/search", params={"q": "Run", "limit": 25}).status_code == 200
    assert seen["limit"] == 25
    assert client.get("/api/v1/sources/navidrome/search", params={"q": "Run", "limit": 26}).status_code == 422
