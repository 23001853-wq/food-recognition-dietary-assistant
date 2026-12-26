"""Test remote orchestration states without claiming a Kaggle GPU was executed."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/watch_kaggle_v41.py"


@pytest.fixture
def watcher():
    """Import the source runner without starting any remote job."""
    spec = importlib.util.spec_from_file_location("v41_watcher", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wait_tracks_real_status_fields(watcher, monkeypatch, tmp_path):
    """Advance only after COMPLETE and persist the resource that was actually queried."""
    states = iter(("QUEUED", "RUNNING", "COMPLETE"))
    monkeypatch.setattr(
        watcher, "command", lambda args, dest: f'job has status "KernelWorkerStatus.{next(states)}"'
    )
    watcher.wait("owner/job", tmp_path, dict(poll_seconds=0))
    result = json.loads((tmp_path / "state.json").read_text())
    assert result["status"] == "COMPLETE"
    assert result["resource"] == "owner/job"


@pytest.mark.parametrize("status", ("ERROR", "CANCELLED"))
def test_wait_rejects_failed_remote_run(watcher, monkeypatch, tmp_path, status):
    """A failed remote run must never be promoted to a completed cleaning stage."""
    monkeypatch.setattr(
        watcher, "command", lambda args, dest: f'job has status "KernelWorkerStatus.{status}"'
    )
    with pytest.raises(RuntimeError, match="Remote run ended"):
        watcher.wait("owner/job", tmp_path, dict(poll_seconds=0))


def test_wait_rejects_unrecognized_output(watcher, monkeypatch, tmp_path):
    """Reject malformed CLI responses rather than silently treating them as success."""
    monkeypatch.setattr(watcher, "command", lambda args, dest: "Temporary service error")
    with pytest.raises(RuntimeError, match="Unrecognized"):
        watcher.wait("owner/job", tmp_path, dict(poll_seconds=0))


def test_download_verification_rejects_corrupt_shard(watcher, tmp_path):
    """Reject modified downloaded bytes before declaring persistence verified."""
    import hashlib

    folder = tmp_path / "visual/run"
    folder.mkdir(parents=True)
    (folder / "review.json").write_text(
        json.dumps(dict(full=True, rows=[dict(image_id="pizza/1")]))
    )
    path = folder / "000000.npz"
    path.write_bytes(b"download changed")
    path.with_suffix(".json").write_text(
        json.dumps(dict(sha256=hashlib.sha256(b"original").hexdigest()))
    )
    with pytest.raises(ValueError, match="shard checksum"):
        watcher.verify_outputs(tmp_path, dict(output="/kaggle/working/visual/run"), dict(train=1))
