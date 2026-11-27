"""FastAPI TestClient coverage for MVC routes, jobs, export, file safety."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.core import config
from app.main import create_app
from app.services.jobs import JobManager


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # Isolate outputs/data under tmp
    out = tmp_path / "outputs"
    data = tmp_path / "data"
    out.mkdir()
    data.mkdir()
    monkeypatch.setattr(config, "OUTPUT_DIR", out)
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "COMPARISON_DIR", out / "comparison")
    monkeypatch.setattr(config, "PERSIAN_DATASET_PATH", data / "mentalchat16k_fa.jsonl")
    monkeypatch.setattr(config, "PROMPTS_DIR", config.ROOT / "prompts")

    app = create_app()
    with TestClient(app) as c:
        yield c


def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Autism Assistant" in r.text
    assert "Quick Label" in r.text


def test_quick_label_get(client):
    with patch("app.controllers.quick_label.get_samples", return_value=()):
        r = client.get("/quick-label")
    assert r.status_code == 200
    assert "Quick Label" in r.text


def test_quick_label_post_mocked(client):
    fake_result = {
        "top_label": "A",
        "top_score": 0.5,
        "labels": ["A"],
        "score_vector": {k: 0.1 for k in "ABCDEFG"},
        "confident": True,
    }
    fake_result["score_vector"]["A"] = 0.5
    labeler = MagicMock()
    labeler.embed_samples.return_value = [[0.0]]
    labeler.score_samples.return_value = [[0.5]]
    labeler.assign_labels.return_value = [fake_result]

    with (
        patch("app.controllers.quick_label.get_samples", return_value=()),
        patch("app.controllers.quick_label.get_labeler", return_value=labeler),
    ):
        r = client.post(
            "/quick-label",
            data={
                "model_key": "minilm",
                "fact_lang": "both",
                "dataset_source": "sample",
                "limit": 5,
                "text": "Eye contact is hard for me.",
            },
        )
    assert r.status_code == 200
    assert "Top category" in r.text
    assert "Social Communication" in r.text or "A" in r.text


def test_pipeline_get(client):
    r = client.get("/pipeline")
    assert r.status_code == 200
    assert "Run Pipeline" in r.text


def test_compare_get(client):
    r = client.get("/compare")
    assert r.status_code == 200
    assert "Compare Models" in r.text
    assert "1_fa_en_minilm" in r.text


def test_results_empty(client):
    r = client.get("/results")
    assert r.status_code == 200
    assert "No run outputs yet" in r.text


def test_results_comparison_empty(client):
    r = client.get("/results/comparison")
    assert r.status_code == 200
    assert "No comparison outputs yet" in r.text


def test_translate_get(client):
    r = client.get("/translate")
    assert r.status_code == 200
    assert "Translate / Export" in r.text


def test_translate_export_mocked(client, tmp_path):
    out = tmp_path / "data" / "export.jsonl"
    with patch(
        "app.controllers.translate.export_for_translation",
        return_value={"count": 3, "path": str(out)},
    ):
        r = client.post(
            "/translate/export",
            data={"limit": 3, "out_path": str(out)},
        )
    assert r.status_code == 200
    assert "Wrote 3 records" in r.text


def test_file_traversal_rejected(client):
    r = client.get("/files/outputs/../../etc/passwd")
    assert r.status_code in {400, 404}


def test_file_serve_allowed(client, tmp_path):
    # config.OUTPUT_DIR already monkeypatched to tmp_path/outputs
    f = config.OUTPUT_DIR / "hello.txt"
    f.write_text("ok", encoding="utf-8")
    r = client.get("/files/outputs/hello.txt")
    assert r.status_code == 200
    assert r.content == b"ok"


def test_job_status_api(client, monkeypatch):
    mgr = JobManager(max_workers=1)
    monkeypatch.setattr("app.controllers.jobs.job_manager", mgr)
    monkeypatch.setattr("app.services.jobs.job_manager", mgr)

    def _work():
        return {"redirect": "/results", "ok": True}

    job = mgr.submit("test", _work)
    # Wait briefly for completion
    import time

    for _ in range(50):
        data = mgr.to_dict(mgr.get(job.id))
        if data["status"] in {"done", "error"}:
            break
        time.sleep(0.05)

    r = client.get(f"/api/jobs/{job.id}")
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == job.id
    assert body["status"] in {"done", "running", "queued"}


def test_pipeline_post_redirects_to_job(client, monkeypatch):
    mgr = JobManager(max_workers=1)
    monkeypatch.setattr("app.controllers.pipeline.job_manager", mgr)

    with patch("app.controllers.pipeline.run_pipeline", return_value={"n_samples": 1}):
        r = client.post(
            "/pipeline",
            data={
                "model_key": "minilm",
                "fact_lang": "en",
                "dataset_source": "sample",
                "limit": 5,
                "out_name": "test_run",
            },
            follow_redirects=False,
        )
    assert r.status_code == 303
    assert r.headers["location"].startswith("/jobs/")
