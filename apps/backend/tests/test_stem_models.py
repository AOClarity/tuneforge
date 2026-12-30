from __future__ import annotations

import json
from pathlib import Path

import pytest
import soundfile as sf
from pydantic import ValidationError

from app.config import get_settings
from app.db import SessionLocal
from app.schemas import (
    ProjectImportRequest,
    SourceImportRequest,
    StemRequest,
)
from app.services.projects import import_project
from app.services.stem_models import configured_stem_model_repo, resolve_stem_model

from .conftest import wait_for_job


def test_stem_models_route_exposes_default_and_two_stems_model(client):
    response = client.get("/api/v1/stem-models")

    assert response.status_code == 200
    models = response.json()["models"]
    assert [(model["id"], model["label"]) for model in models] == [
        ("htdemucs_6s", "Default (6 stems model)"),
        ("htdemucs_ft", "2 stems model"),
        ("bs_roformer_sw", "BS-Roformer SW (6 stems)"),
    ]
    assert models[0]["default"] is True
    assert models[0]["sourceCount"] == 6
    assert models[1]["sourceCount"] == 2
    assert models[2]["sourceCount"] == 6


def test_stem_model_resolver_defaults_to_six_stems_model():
    assert resolve_stem_model(None).id == "htdemucs_6s"


def test_stem_model_registry_accepts_bs_roformer_sw_and_keeps_existing_ids():
    from app.services.stem_models import STEM_MODELS, resolve_stem_model_id

    roformer = STEM_MODELS["bs_roformer_sw"]
    assert roformer.mode == "six_stems"
    assert roformer.sources == ("vocals", "drums", "bass", "guitar", "piano", "other")
    assert resolve_stem_model_id("bs_roformer_sw") == "bs_roformer_sw"
    assert resolve_stem_model_id("bs_roformer") == "bs_roformer_sw"
    assert resolve_stem_model_id("roformer") == "bs_roformer_sw"
    # Existing ids and aliases keep resolving to themselves.
    assert resolve_stem_model_id("htdemucs_6s") == "htdemucs_6s"
    assert resolve_stem_model_id("htdemucs_ft") == "htdemucs_ft"
    assert resolve_stem_model_id("six_stems") == "htdemucs_6s"
    assert resolve_stem_model_id("two_stems") == "htdemucs_ft"
    assert resolve_stem_model(None).id == "htdemucs_6s"


def test_stem_model_registry_rejects_unknown_id():
    from app.errors import AppError
    from app.services.stem_models import resolve_stem_model_id

    with pytest.raises(AppError) as exc_info:
        resolve_stem_model_id("not_a_real_model")
    assert exc_info.value.code == "UNSUPPORTED_STEM_MODEL"
    assert exc_info.value.status_code == 422


def test_roformer_catalog_entry_has_pinned_artifacts():
    from app.engines.roformer_model import (
        ROFORMER_CHECKPOINT_FILENAME,
        ROFORMER_CONFIG_FILENAME,
        expected_roformer_files,
        roformer_artifacts,
    )

    artifacts = roformer_artifacts()
    names = {artifact.name for artifact in artifacts}
    assert names == {ROFORMER_CHECKPOINT_FILENAME, ROFORMER_CONFIG_FILENAME}
    checkpoint = next(item for item in artifacts if item.name == ROFORMER_CHECKPOINT_FILENAME)
    assert checkpoint.size == 699412152
    assert checkpoint.sha256 == "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e"
    assert "enerjazzer/BS-ROFO-SW-Fixed/resolve/" in checkpoint.url
    expected = expected_roformer_files()
    assert {item.path.name for item in expected} == names
    assert all(item.size > 0 and item.sha256 for item in expected)


def _create_project_without_import_jobs(source_path: Path) -> str:
    with SessionLocal() as session:
        project = import_project(
            session,
            source_path=str(source_path),
            copy_into_project=True,
            display_name=None,
        )
        project_id = project.id
        session.commit()
    return project_id


def test_unconfigured_model_repo_uses_pinned_hugging_face_cache(client, sample_stereo_audio_file, monkeypatch):
    monkeypatch.delenv("TUNEFORGE_DEMUCS_MODEL_REPO", raising=False)
    get_settings.cache_clear()
    seen_model_repos: list[Path | None] = []

    def fake_separate_sources(
        source_path: Path,
        output_paths: dict[str, Path],
        *,
        model: str,
        device: str,
        model_repo: Path | None = None,
        on_progress=None,
        should_cancel=None,
        register_process=None,
        unregister_process=None,
    ):
        del model, device, should_cancel, register_process, unregister_process
        seen_model_repos.append(model_repo)
        signal, sample_rate = sf.read(source_path, always_2d=True)
        for output_path in output_paths.values():
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, signal, sample_rate)
        if on_progress:
            on_progress(98)
        return {"engine": "demucs", "model": "htdemucs_6s", "requested_device": "auto", "device": "cpu"}

    monkeypatch.setattr("app.services.stems.separate_sources", fake_separate_sources)

    project_id = _create_project_without_import_jobs(sample_stereo_audio_file)
    stem_job = client.post(
        f"/api/v1/projects/{project_id}/stems",
        json={"mode": "stems", "stem_model": "htdemucs_6s", "output_format": "wav"},
    ).json()["job"]
    final_job = wait_for_job(client, stem_job["id"])

    assert final_job["status"] == "completed"
    assert seen_model_repos == [None]


def test_configured_missing_model_repo_fails_stem_job(client, sample_stereo_audio_file, tmp_path, monkeypatch):
    monkeypatch.setenv("TUNEFORGE_DEMUCS_MODEL_REPO", str(tmp_path / "missing-demucs"))
    get_settings.cache_clear()

    project_id = _create_project_without_import_jobs(sample_stereo_audio_file)
    stem_job = client.post(
        f"/api/v1/projects/{project_id}/stems",
        json={"mode": "stems", "stem_model": "htdemucs_6s", "output_format": "wav"},
    ).json()["job"]
    final_job = wait_for_job(client, stem_job["id"])

    assert final_job["status"] == "failed"
    assert final_job["error_message"] == (
        "Bundled Demucs model assets are missing, so TuneForge cannot separate stems. "
        "Next: Repair the configured Demucs model repository or reinstall the model bundle, then retry."
    )


def test_configured_legacy_model_repo_fails_with_migration_guidance(
    client, sample_stereo_audio_file, tmp_path, monkeypatch
):
    repo = tmp_path / "legacy-demucs"
    repo.mkdir()
    (repo / "htdemucs_6s.yaml").touch()
    (repo / "5c90dfd2-34c22ccb.th").touch()
    monkeypatch.setenv("TUNEFORGE_DEMUCS_MODEL_REPO", str(repo))
    get_settings.cache_clear()

    project_id = _create_project_without_import_jobs(sample_stereo_audio_file)
    stem_job = client.post(
        f"/api/v1/projects/{project_id}/stems",
        json={"mode": "stems", "stem_model": "htdemucs_6s", "output_format": "wav"},
    ).json()["job"]
    final_job = wait_for_job(client, stem_job["id"])

    assert final_job["status"] == "failed"
    assert final_job["error_message"] == (
        "Legacy Demucs .th assets are unsupported; recreate using current TuneForge "
        "(`pnpm models:demucs:prepare`). Next: Legacy Demucs .th assets are unsupported; "
        "recreate using current TuneForge (`pnpm models:demucs:prepare`)."
    )


def test_explicit_model_repo_wins_over_model_bundle(tmp_path: Path, monkeypatch):
    explicit_repo = tmp_path / "explicit"
    bundle = tmp_path / "bundle"
    monkeypatch.setenv("TUNEFORGE_DEMUCS_MODEL_REPO", str(explicit_repo))
    monkeypatch.setenv("TUNEFORGE_MODEL_BUNDLE_DIR", str(bundle))
    get_settings.cache_clear()

    assert configured_stem_model_repo() == explicit_repo


def test_v1_non_demucs_model_bundle_falls_through_to_hugging_face(tmp_path: Path, monkeypatch):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(
        json.dumps({"version": 1, "torch_checkpoints": []}),
        encoding="utf-8",
    )
    monkeypatch.delenv("TUNEFORGE_DEMUCS_MODEL_REPO", raising=False)
    monkeypatch.setenv("TUNEFORGE_MODEL_BUNDLE_DIR", str(bundle))
    get_settings.cache_clear()

    assert configured_stem_model_repo() is None


def test_v2_empty_demucs_model_bundle_falls_through_to_hugging_face(tmp_path: Path, monkeypatch):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                "version": 2,
                "torch_checkpoints": [],
                "demucs_hf_models": [],
                "whisper_models": [],
                "crema_onnx_files": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("TUNEFORGE_DEMUCS_MODEL_REPO", raising=False)
    monkeypatch.setenv("TUNEFORGE_MODEL_BUNDLE_DIR", str(bundle))
    get_settings.cache_clear()

    assert configured_stem_model_repo() is None


def test_valid_demucs_model_bundle_has_inference_precedence(tmp_path: Path, monkeypatch):
    bundle = tmp_path / "bundle"
    monkeypatch.delenv("TUNEFORGE_DEMUCS_MODEL_REPO", raising=False)
    monkeypatch.setenv("TUNEFORGE_MODEL_BUNDLE_DIR", str(bundle))
    monkeypatch.setattr(
        "app.services.stem_models.demucs_model_bundle_repo",
        lambda configured_bundle: configured_bundle / "demucs",
    )
    get_settings.cache_clear()

    assert configured_stem_model_repo() == bundle / "demucs"


ROFORMER_REQUEST_IDS = ("bs_roformer_sw", "bs_roformer", "roformer", "roformer_sw")


@pytest.mark.parametrize("stem_model", ROFORMER_REQUEST_IDS)
def test_stem_request_validates_bs_roformer_aliases(stem_model: str):
    assert StemRequest(mode="stems", stem_model=stem_model).stem_model == stem_model


@pytest.mark.parametrize("stem_model", ROFORMER_REQUEST_IDS)
def test_stem_request_rejects_roformer_in_two_stem_mode(stem_model: str):
    with pytest.raises(ValidationError, match="two_stem mode requires a two-stem model"):
        StemRequest(mode="two_stem", stem_model=stem_model)


def test_import_request_schemas_accept_bs_roformer_aliases():
    assert ProjectImportRequest(
        source_path="/tmp/song.wav", stem_model="bs_roformer_sw"
    ).stem_model == "bs_roformer_sw"
    assert SourceImportRequest(ref="abc12345678", stem_model="bs_roformer").stem_model == "bs_roformer"


def test_stems_endpoint_accepts_bs_roformer_sw_and_runs_selected_model(
    client, sample_stereo_audio_file: Path, monkeypatch
):
    from app.services import stem_models as stem_models_service

    monkeypatch.setattr(
        stem_models_service,
        "_roformer_model_availability",
        lambda: stem_models_service.StemModelAvailability(True),
    )
    selected_models: list[str] = []

    def fake_separate_sources(
        source_path: Path,
        output_paths: dict[str, Path],
        *,
        model: str,
        device: str,
        model_repo=None,
        on_progress=None,
        should_cancel=None,
        register_process=None,
        unregister_process=None,
    ):
        del model_repo, should_cancel, register_process, unregister_process
        selected_models.append(model)
        signal, sample_rate = sf.read(source_path, always_2d=True)
        for index, output_path in enumerate(output_paths.values(), start=1):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, signal * (index / 10), sample_rate)
        if on_progress:
            on_progress(98)
        return {"engine": "bs-roformer", "model": model, "requested_device": device, "device": "cpu"}

    monkeypatch.setattr("app.services.stems.separate_sources", fake_separate_sources)

    project_id = _create_project_without_import_jobs(sample_stereo_audio_file)
    response = client.post(
        f"/api/v1/projects/{project_id}/stems",
        json={"mode": "stems", "stem_model": "bs_roformer_sw", "output_format": "wav", "force": True},
    )

    assert response.status_code == 200
    stem_job = response.json()["job"]
    assert stem_job["stem_model"] == "bs_roformer_sw"
    assert stem_job["stem_model_label"] == "BS-Roformer SW (6 stems)"

    final_job = wait_for_job(client, stem_job["id"])
    assert final_job["status"] == "completed"
    assert selected_models == ["bs_roformer_sw"]

    artifacts = client.get(f"/api/v1/projects/{project_id}/artifacts").json()["artifacts"]
    roformer_stems = [
        artifact for artifact in artifacts if artifact["metadata"].get("stem_model") == "bs_roformer_sw"
    ]
    assert {artifact["type"] for artifact in roformer_stems} == {
        "vocal_stem",
        "drums_stem",
        "bass_stem",
        "guitar_stem",
        "piano_stem",
        "other_stem",
    }


def test_stems_endpoint_rejects_two_stem_mode_with_bs_roformer(client, sample_stereo_audio_file: Path):
    project_id = _create_project_without_import_jobs(sample_stereo_audio_file)
    response = client.post(
        f"/api/v1/projects/{project_id}/stems",
        json={"mode": "two_stem", "stem_model": "bs_roformer_sw", "output_format": "wav"},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_unavailable_bs_roformer_sw_fails_stem_job_like_other_models(
    client, sample_stereo_audio_file: Path, monkeypatch
):
    from app.services import stem_models as stem_models_service

    monkeypatch.setattr(
        stem_models_service,
        "_roformer_model_availability",
        lambda: stem_models_service.StemModelAvailability(
            False,
            "Pinned BS-Roformer model files are missing.",
            "Reinstall the pinned BS-Roformer model assets or repair the model cache, then retry.",
            "missing",
        ),
    )

    project_id = _create_project_without_import_jobs(sample_stereo_audio_file)
    stem_job = client.post(
        f"/api/v1/projects/{project_id}/stems",
        json={"mode": "stems", "stem_model": "bs_roformer_sw", "output_format": "wav", "force": True},
    ).json()["job"]
    final_job = wait_for_job(client, stem_job["id"])

    assert final_job["status"] == "failed"
    assert final_job["error_message"] == (
        "Pinned BS-Roformer model files are missing. Next: Reinstall the pinned BS-Roformer model "
        "assets or repair the model cache, then retry."
    )


def test_projects_import_accepts_bs_roformer_sw(client, sample_audio_file: Path):
    from sqlalchemy import select

    from app.models import Job

    response = client.post(
        "/api/v1/projects/import",
        json={"source_path": str(sample_audio_file), "stem_model": "bs_roformer_sw"},
    )

    assert response.status_code == 200
    project_id = response.json()["project"]["id"]
    with SessionLocal() as session:
        stem_jobs = list(
            session.scalars(select(Job).where(Job.project_id == project_id, Job.type == "stems"))
        )
    assert [job.payload_json["stem_model"] for job in stem_jobs] == ["bs_roformer_sw"]
    assert [job.payload_json["stem_model_label"] for job in stem_jobs] == ["BS-Roformer SW (6 stems)"]
