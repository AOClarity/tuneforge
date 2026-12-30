from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import ensure_data_dirs, get_settings
from app.db import SessionLocal, reconfigure_engine, run_migrations
from app.models import Project
from app.services.artifacts import register_artifact


def _prepare_database() -> None:
    settings = get_settings()
    ensure_data_dirs(settings)
    reconfigure_engine(settings)
    run_migrations(settings)


def _register_wav_artifact(tmp_path: Path, project_id: str, artifact_id: str) -> str:
    source_path = tmp_path / f"{project_id}-source.wav"
    imported_path = tmp_path / f"{project_id}-imported.wav"
    wav_path = tmp_path / f"{artifact_id}.wav"
    wav_path.write_bytes(b"RIFF" + b"\x00" * 40)

    with SessionLocal() as session:
        session.add(
            Project(
                id=project_id,
                display_name="Stream Cache Test",
                source_sha256=f"{len(project_id):064x}",
                source_path=str(source_path),
                imported_path=str(imported_path),
            )
        )
        session.flush()
        artifact = register_artifact(
            session,
            project_id=project_id,
            artifact_type="stem_vocals",
            artifact_format="wav",
            path=wav_path,
            artifact_id=artifact_id,
            generated_by="test",
        )
        session.commit()
        return artifact.id


def _touch(path: Path) -> None:
    """Rewrite the file so its mtime (and therefore its ETag) moves forward."""
    path.write_bytes(b"RIFF" + b"\x00" * 40 + b"re-rendered")
    future = time.time() + 5
    os.utime(path, (future, future))


def test_stream_advertises_revalidating_cache_policy(client: TestClient, tmp_path: Path) -> None:
    artifact_id = _register_wav_artifact(tmp_path, "proj_stream_policy", "art_stream_policy_0000")

    response = client.get(f"/api/v1/artifacts/{artifact_id}/stream")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, max-age=0, must-revalidate"
    assert response.headers["etag"]
    assert response.headers["last-modified"]
    assert response.headers["content-disposition"].startswith("inline;")


def test_matching_etag_returns_304_without_body(client: TestClient, tmp_path: Path) -> None:
    artifact_id = _register_wav_artifact(tmp_path, "proj_stream_304", "art_stream_304_0000000")

    first = client.get(f"/api/v1/artifacts/{artifact_id}/stream")
    second = client.get(
        f"/api/v1/artifacts/{artifact_id}/stream",
        headers={"if-none-match": first.headers["etag"]},
    )

    assert second.status_code == 304
    assert second.content == b""
    assert second.headers["etag"] == first.headers["etag"]
    assert "content-length" not in second.headers


def test_matching_etag_beats_a_range_request(client: TestClient, tmp_path: Path) -> None:
    artifact_id = _register_wav_artifact(tmp_path, "proj_stream_range", "art_stream_range_000000")

    first = client.get(f"/api/v1/artifacts/{artifact_id}/stream")
    resumed = client.get(
        f"/api/v1/artifacts/{artifact_id}/stream",
        headers={"if-none-match": first.headers["etag"], "range": "bytes=8-47"},
    )

    assert resumed.status_code == 304


def test_weak_validator_comparison_is_accepted(client: TestClient, tmp_path: Path) -> None:
    artifact_id = _register_wav_artifact(tmp_path, "proj_stream_weak", "art_stream_weak_0000000")

    first = client.get(f"/api/v1/artifacts/{artifact_id}/stream")
    weak = "W/" + first.headers["etag"]
    response = client.get(
        f"/api/v1/artifacts/{artifact_id}/stream", headers={"if-none-match": weak}
    )

    assert response.status_code == 304


def test_stale_etag_revalidates_after_an_in_place_rewrite(
    client: TestClient, tmp_path: Path
) -> None:
    artifact_id = _register_wav_artifact(tmp_path, "proj_stream_stale", "art_stream_stale_000000")
    stream_path = tmp_path / f"{artifact_id}.wav"

    first = client.get(f"/api/v1/artifacts/{artifact_id}/stream")
    _touch(stream_path)
    replay = client.get(
        f"/api/v1/artifacts/{artifact_id}/stream",
        headers={"if-none-match": first.headers["etag"]},
    )

    assert replay.status_code == 200
    assert replay.headers["etag"] != first.headers["etag"]
    assert len(replay.content) == len(stream_path.read_bytes())


def test_if_modified_since_returns_304_for_unmodified_file(
    client: TestClient, tmp_path: Path
) -> None:
    artifact_id = _register_wav_artifact(tmp_path, "proj_stream_since", "art_stream_since_000000")

    first = client.get(f"/api/v1/artifacts/{artifact_id}/stream")
    response = client.get(
        f"/api/v1/artifacts/{artifact_id}/stream",
        headers={"if-modified-since": first.headers["last-modified"]},
    )

    assert response.status_code == 304


def test_malformed_if_modified_since_falls_back_to_full_response(
    client: TestClient, tmp_path: Path
) -> None:
    artifact_id = _register_wav_artifact(tmp_path, "proj_stream_bad", "art_stream_bad_00000000")

    response = client.get(
        f"/api/v1/artifacts/{artifact_id}/stream",
        headers={"if-modified-since": "not-a-date"},
    )

    assert response.status_code == 200


def test_missing_artifact_still_returns_404(client: TestClient) -> None:
    response = client.get("/api/v1/artifacts/art_does_not_exist_00000000000/stream")

    assert response.status_code == 404
