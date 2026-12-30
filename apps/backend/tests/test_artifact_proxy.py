from __future__ import annotations

import hashlib
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import ensure_data_dirs, get_settings
from app.db import SessionLocal, reconfigure_engine, run_migrations
from app.models import Artifact, Project
from app.services import audio_proxy
from app.services.artifacts import refresh_artifact_file_metadata, register_artifact
from app.engines.audio_encoding import validate_audio_file
from app.services.audio_proxy import ensure_audio_proxy, proxy_path_for


def _prepare_database() -> None:
    settings = get_settings()
    ensure_data_dirs(settings)
    reconfigure_engine(settings)
    run_migrations(settings)


def _write_wav(path: Path, frequency: float = 440.0) -> None:
    """Small stereo sine fixture, synthesised like the conftest audio fixtures."""
    sample_rate = 22050
    duration = 0.5
    timeline = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    left = 0.4 * np.sin(2 * np.pi * frequency * timeline)
    right = 0.3 * np.sin(2 * np.pi * frequency * 1.5 * timeline)
    sf.write(path, np.column_stack([left, right]), sample_rate)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg binary not installed")
def test_real_transcode_produces_a_streamable_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercises the real ffmpeg pass end to end.

    Every other test in this module replaces `transcode_preview_proxy`, which hides the
    validation that runs inside it. The first deployed run of this feature failed with
    `INVALID_AUDIO_FILE: Audio filename does not match its declared format` because the
    staging file is named `.<name>.m4a.part` and a suffix check rejected it. This test
    does not monkeypatch the transcoder, so that class of bug cannot pass silently again.
    """
    monkeypatch.setenv("TUNEFORGE_PREVIEW_FORMAT", "m4a")
    get_settings.cache_clear()
    _prepare_database()
    project_id = "proj_proxy_real_transcode"
    artifact_id = "art_proxy_real_transcode_0001"
    _register_audio_artifact(tmp_path, project_id, artifact_id)

    with SessionLocal() as session:
        parent = session.get(Artifact, artifact_id)
        settings = get_settings()
        proxy = ensure_audio_proxy(session, parent, settings)

        assert proxy is not None
        assert proxy.format == "m4a"
        proxy_file = Path(proxy.path)
        assert proxy_file.is_file()
        assert proxy_file.suffix == ".m4a"
        assert proxy_file.stat().st_size > 0
        # No staging dotfile may survive a successful pass.
        assert not list(proxy_file.parent.glob(".*.part"))
        validate_audio_file(proxy_file, "m4a")


class _FakeTranscoder:
    """Stands in for the ffmpeg pass so the suite never needs the binary."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls: list[tuple[Path, Path, str]] = []
        self._lock = threading.Lock()

    def __call__(self, source_path: Path, destination_path: Path, *, bitrate: str, settings: object) -> None:
        with self._lock:
            self.calls.append((Path(source_path), Path(destination_path), str(bitrate)))
        if self.delay:
            time.sleep(self.delay)
        payload = self.payload_for(Path(source_path), bitrate)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        destination_path.write_bytes(payload)

    @staticmethod
    def payload_for(source_path: Path, bitrate: str) -> bytes:
        # Derive content from the parent bytes so a re-render changes it too.
        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        return b"FAKE-M4A " + bitrate.encode() + b" " + digest.encode()


@pytest.fixture()
def m4a_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TUNEFORGE_PREVIEW_FORMAT", "m4a")
    get_settings.cache_clear()


def _register_audio_artifact(tmp_path: Path, project_id: str, artifact_id: str, *, frequency: float = 440.0) -> Path:
    """Register a real tiny-WAV vocal stem; returns the parent WAV path."""
    wav_path = tmp_path / f"{artifact_id}.wav"
    _write_wav(wav_path, frequency)
    with SessionLocal() as session:
        session.add(
            Project(
                id=project_id,
                display_name="Audio Proxy Test",
                source_sha256=f"{len(project_id):064x}",
                source_path=str(tmp_path / f"{project_id}-source.wav"),
                imported_path=str(tmp_path / f"{project_id}-imported.wav"),
            )
        )
        session.flush()
        register_artifact(
            session,
            project_id=project_id,
            artifact_type="vocal_stem",
            artifact_format="wav",
            path=wav_path,
            artifact_id=artifact_id,
            generated_by="test",
        )
        session.commit()
    return wav_path


def _preview_rows() -> list[Artifact]:
    with SessionLocal() as session:
        stmt = select(Artifact).where(Artifact.type == "preview_audio")
        return list(session.scalars(stmt))


def test_proxy_created_once_and_reused(
    client: TestClient, tmp_path: Path, m4a_preview: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_database()
    fake = _FakeTranscoder()
    monkeypatch.setattr(audio_proxy, "transcode_preview_proxy", fake)
    artifact_id = "art_proxy_reuse_000000"
    wav_path = _register_audio_artifact(tmp_path, "proj_proxy_reuse", artifact_id)

    first = client.get(f"/api/v1/artifacts/{artifact_id}/stream?variant=preview")
    second = client.get(f"/api/v1/artifacts/{artifact_id}/stream?variant=preview")

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.headers["content-type"] == "audio/mp4"
    expected = _FakeTranscoder.payload_for(wav_path, "192k")
    assert first.content == expected
    assert second.content == expected
    assert len(fake.calls) == 1
    # Staged write, then an atomic move onto the deterministic final path.
    staged = fake.calls[0][1]
    assert staged.name.endswith(".part")
    rows = _preview_rows()
    assert len(rows) == 1
    with SessionLocal() as session:
        parent = session.get(Artifact, artifact_id)
        assert parent is not None
        settings = get_settings()
        final_path = proxy_path_for(parent, settings)
        assert staged.parent == final_path.parent
        assert final_path.read_bytes() == expected
        assert not staged.exists()
        assert rows[0].metadata_json["parent_content_sha256"] == parent.content_sha256
    metadata = rows[0].metadata_json
    assert metadata["parent_artifact_id"] == artifact_id
    assert metadata["bitrate"] == "192k"
    assert rows[0].format == "m4a"


def test_concurrent_preview_requests_yield_one_file_and_one_artifact_id(
    client: TestClient, tmp_path: Path, m4a_preview: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_database()
    fake = _FakeTranscoder(delay=0.4)
    monkeypatch.setattr(audio_proxy, "transcode_preview_proxy", fake)
    artifact_id = "art_proxy_race_0000000"
    _register_audio_artifact(tmp_path, "proj_proxy_race", artifact_id)
    url = f"/api/v1/artifacts/{artifact_id}/stream?variant=preview"
    responses: list = []

    def worker() -> None:
        responses.append(client.get(url))

    threads = [threading.Thread(target=worker), threading.Thread(target=worker)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(responses) == 2
    assert all(response.status_code == 200 for response in responses)
    assert responses[0].content == responses[1].content
    assert responses[0].headers["etag"] == responses[1].headers["etag"]
    assert len(fake.calls) == 1
    rows = _preview_rows()
    assert len(rows) == 1
    with SessionLocal() as session:
        parent = session.get(Artifact, artifact_id)
        assert parent is not None
        assert proxy_path_for(parent, get_settings()).is_file()
        # The client-facing descriptor names the single proxy artifact id.
        descriptor = client.get(f"/api/v1/artifacts/{artifact_id}/proxy").json()
        assert descriptor["available"] is True
        assert descriptor["proxy_artifact_id"] == rows[0].id


def test_parent_re_render_rebuilds_stale_proxy(
    client: TestClient, tmp_path: Path, m4a_preview: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_database()
    fake = _FakeTranscoder()
    monkeypatch.setattr(audio_proxy, "transcode_preview_proxy", fake)
    artifact_id = "art_proxy_stale_000000"
    wav_path = _register_audio_artifact(tmp_path, "proj_proxy_stale", artifact_id)

    first = client.get(f"/api/v1/artifacts/{artifact_id}/stream?variant=preview")
    assert first.status_code == 200
    proxy_id_before = _preview_rows()[0].id
    with SessionLocal() as session:
        parent = session.get(Artifact, artifact_id)
        assert parent is not None
        sha_before = parent.content_sha256

    _write_wav(wav_path, frequency=330.0)
    with SessionLocal() as session:
        parent = session.get(Artifact, artifact_id)
        assert parent is not None
        refresh_artifact_file_metadata(parent, wav_path)
        session.commit()

    second = client.get(f"/api/v1/artifacts/{artifact_id}/stream?variant=preview")

    assert second.status_code == 200
    assert len(fake.calls) == 2
    assert second.content != first.content
    assert second.content == _FakeTranscoder.payload_for(wav_path, "192k")
    rows = _preview_rows()
    assert len(rows) == 1
    # The row is refreshed in place: stable id, parent hash moved forward.
    assert rows[0].id == proxy_id_before
    assert rows[0].metadata_json["parent_content_sha256"] != sha_before
    with SessionLocal() as session:
        parent = session.get(Artifact, artifact_id)
        assert parent is not None
        assert rows[0].metadata_json["parent_content_sha256"] == parent.content_sha256


def test_preview_variant_on_non_audio_streams_original(
    client: TestClient, tmp_path: Path, m4a_preview: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_database()
    fake = _FakeTranscoder()
    monkeypatch.setattr(audio_proxy, "transcode_preview_proxy", fake)
    artifact_id = "art_proxy_json_00000000"
    json_path = tmp_path / "analysis.json"
    json_path.write_bytes(b'{"chords": ["Am7"], "tempo": 120}')
    with SessionLocal() as session:
        session.add(
            Project(
                id="proj_proxy_json",
                display_name="Audio Proxy Test",
                source_sha256=f"{'proj_proxy_json':0>64}",
                source_path=str(tmp_path / "src.wav"),
                imported_path=str(tmp_path / "imp.wav"),
            )
        )
        session.flush()
        register_artifact(
            session,
            project_id="proj_proxy_json",
            artifact_type="analysis_json",
            artifact_format="json",
            path=json_path,
            artifact_id=artifact_id,
            generated_by="test",
        )
        session.commit()

    response = client.get(f"/api/v1/artifacts/{artifact_id}/stream?variant=preview")

    assert response.status_code == 200
    assert response.content == b'{"chords": ["Am7"], "tempo": 120}'
    assert fake.calls == []
    assert _preview_rows() == []


def test_wav_preview_format_never_transcodes(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_database()
    monkeypatch.delenv("TUNEFORGE_PREVIEW_FORMAT", raising=False)
    get_settings.cache_clear()
    fake = _FakeTranscoder()
    monkeypatch.setattr(audio_proxy, "transcode_preview_proxy", fake)
    artifact_id = "art_proxy_wav_00000000"
    wav_path = _register_audio_artifact(tmp_path, "proj_proxy_wav", artifact_id)

    plain = client.get(f"/api/v1/artifacts/{artifact_id}/stream")
    preview = client.get(f"/api/v1/artifacts/{artifact_id}/stream?variant=preview")

    assert plain.status_code == 200
    assert preview.status_code == 200
    assert preview.content == wav_path.read_bytes()
    assert fake.calls == []
    assert _preview_rows() == []


def test_unknown_variant_returns_422(
    client: TestClient, tmp_path: Path, m4a_preview: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_database()
    fake = _FakeTranscoder()
    monkeypatch.setattr(audio_proxy, "transcode_preview_proxy", fake)
    artifact_id = "art_proxy_422_00000000"
    _register_audio_artifact(tmp_path, "proj_proxy_422", artifact_id)

    response = client.get(f"/api/v1/artifacts/{artifact_id}/stream?variant=lowquality")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"
    assert fake.calls == []
    assert _preview_rows() == []


def test_range_request_on_proxy_returns_206(
    client: TestClient, tmp_path: Path, m4a_preview: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_database()
    fake = _FakeTranscoder()
    monkeypatch.setattr(audio_proxy, "transcode_preview_proxy", fake)
    artifact_id = "art_proxy_range_000000"
    wav_path = _register_audio_artifact(tmp_path, "proj_proxy_range", artifact_id)
    expected = _FakeTranscoder.payload_for(wav_path, "192k")

    response = client.get(
        f"/api/v1/artifacts/{artifact_id}/stream?variant=preview",
        headers={"range": "bytes=0-3"},
    )

    assert response.status_code == 206
    assert response.content == expected[:4]
    assert response.headers["content-range"] == f"bytes 0-3/{len(expected)}"
    assert response.headers["cache-control"] == "private, max-age=0, must-revalidate"
    assert response.headers["etag"]


def test_proxy_descriptor_wav_reports_disabled_without_transcode(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_database()
    monkeypatch.delenv("TUNEFORGE_PREVIEW_FORMAT", raising=False)
    get_settings.cache_clear()
    fake = _FakeTranscoder()
    monkeypatch.setattr(audio_proxy, "transcode_preview_proxy", fake)
    artifact_id = "art_proxy_desc_w_00000"
    _register_audio_artifact(tmp_path, "proj_proxy_desc_w", artifact_id)

    descriptor = client.get(f"/api/v1/artifacts/{artifact_id}/proxy")

    assert descriptor.status_code == 200
    payload = descriptor.json()
    assert payload["preview_format"] == "wav"
    assert payload["proxy_enabled"] is False
    assert payload["available"] is False
    assert payload["proxy_artifact_id"] is None
    assert payload["stream_url"] is None
    assert fake.calls == []
    assert _preview_rows() == []


def test_proxy_descriptor_m4a_reports_preview_url(
    client: TestClient, tmp_path: Path, m4a_preview: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_database()
    fake = _FakeTranscoder()
    monkeypatch.setattr(audio_proxy, "transcode_preview_proxy", fake)
    artifact_id = "art_proxy_desc_m_00000"
    wav_path = _register_audio_artifact(tmp_path, "proj_proxy_desc_m", artifact_id)

    descriptor = client.get(f"/api/v1/artifacts/{artifact_id}/proxy")

    assert descriptor.status_code == 200
    payload = descriptor.json()
    assert payload["preview_format"] == "m4a"
    assert payload["bitrate"] == "192k"
    assert payload["proxy_enabled"] is True
    assert payload["available"] is True
    assert payload["proxy_format"] == "m4a"
    assert payload["proxy_artifact_id"] == _preview_rows()[0].id
    assert payload["size_bytes"] == len(fake.payload_for(wav_path, "192k"))
    stream = client.get(payload["stream_url"])
    assert stream.status_code == 200
    assert stream.content == fake.payload_for(wav_path, "192k")
    assert len(fake.calls) == 1


def test_ensure_audio_proxy_is_directly_callable(
    tmp_path: Path, m4a_preview: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_database()
    fake = _FakeTranscoder()
    monkeypatch.setattr(audio_proxy, "transcode_preview_proxy", fake)
    artifact_id = "art_proxy_svc_00000000"
    _register_audio_artifact(tmp_path, "proj_proxy_service", artifact_id)
    settings = get_settings()

    with SessionLocal() as session:
        parent = session.get(Artifact, artifact_id)
        assert parent is not None
        proxy = ensure_audio_proxy(session, parent, settings)
        assert proxy is not None
        proxy_id = proxy.id
        # A second call returns the same artifact without a second transcode.
        again = ensure_audio_proxy(session, parent, settings)
        assert again is not None
        assert again.id == proxy_id
    assert len(fake.calls) == 1
