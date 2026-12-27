"""Wait for actual Kaggle outputs and advance the full visual extraction automatically."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.inventory import digest

CONFIG = Path("configs/v41/remote.json")
CLI = Path(sys.executable).with_name("kaggle.exe")
MAX_WAIT_SECONDS = 21600
CLI_TIMEOUT_SECONDS = 180


def verify_outputs(target, result, preflight):
    """Verify downloaded shard checksums, row coverage and index files before reporting success."""
    folder = target / Path(result["output"]).relative_to("/kaggle/working")
    review = json.loads((folder / "review.json").read_text())
    ids = [row["image_id"] for row in review["rows"]]
    if len(ids) != preflight["train"] or len(set(ids)) != len(ids) or not review["full"]:
        raise ValueError("Incomplete downloaded review coverage")
    count = 0
    for path in folder.glob("*.npz"):
        proof = json.loads(path.with_suffix(".json").read_text())
        if digest(path) != proof["sha256"]:
            raise ValueError("Downloaded embedding shard checksum mismatch")
        count += 1
    if not count:
        raise ValueError("Downloaded embeddings missing")
    index = folder / "faiss"
    metadata = json.loads((index / "metadata.json").read_text())
    if json.loads((index / "ids.json").read_text()) != ids:
        raise ValueError("Downloaded index ID mismatch")
    if any(digest(index / name) != expected for name, expected in metadata["files"].items()):
        raise ValueError("Downloaded FAISS checksum mismatch")
    return dict(shards_verified=count, rows=len(ids), persisted_download_verified=True)


def command(arguments, destination):
    """Run authenticated CLI commands without printing or persisting credentials."""
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [str(CLI), *arguments],
        capture_output=True,
        text=True,
        encoding="utf8",
        env=environment,
        timeout=CLI_TIMEOUT_SECONDS,
    )
    destination.write_text(result.stdout + result.stderr, encoding="utf8")
    if result.returncode:
        raise RuntimeError(f"Kaggle command failed, see {destination}")
    return result.stdout


def wait(resource, folder, cfg):
    """Poll a remote job with a bounded budget, recording actual lifecycle states."""
    started, previous = time.monotonic(), None
    while time.monotonic() - started < MAX_WAIT_SECONDS:
        output = command(["kernels", "status", resource], folder / "remote_status.log")
        match = re.search(r"KernelWorkerStatus\.([A-Z]+)", output)
        if not match:
            raise RuntimeError("Unrecognized remote status")
        status = match[1]
        atomic_write_json(
            folder / "state.json",
            dict(
                resource=resource,
                status=status,
                utc=datetime.now(UTC).isoformat(),
                elapsed_seconds=time.monotonic() - started,
            ),
        )
        if status != previous:
            print(resource, status, flush=True)
            previous = status
        if status == "COMPLETE":
            return
        if status not in {"QUEUED", "RUNNING"}:
            raise RuntimeError(f"Remote run ended with {status}")
        time.sleep(cfg["poll_seconds"])
    raise TimeoutError("Kaggle queue/runtime exceeded monitoring budget")


def main():
    """Validate real GPU preflight, launch cleaning and download durable output automatically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    options = parser.parse_args()
    cfg = json.loads(options.config.read_text())
    report = Path(cfg["report"])
    report.mkdir(parents=True, exist_ok=True)
    try:
        wait(cfg["preflight_id"], report, cfg)
        preflight = report / "preflight-output"
        if not (preflight / "preflight.json").exists():
            command(
                ["kernels", "output", cfg["preflight_id"], "-p", str(preflight.resolve())],
                report / "preflight_download.log",
            )
        preflight_result = json.loads((preflight / "preflight.json").read_text())
        if preflight_result["status"] != "PASS" or not preflight_result["gpu"]:
            raise RuntimeError("Preflight failed to verify real GPU and official data")
        staging = Path("artifacts/kaggle/v41-full-visual")
        staging.mkdir(parents=True, exist_ok=True)
        shutil.copyfile("scripts/kaggle_visual_full_v41.py", staging / "visual.py")
        metadata = dict(
            id=cfg["visual_id"],
            title="V41 Full Visual Cleaning",
            code_file="visual.py",
            language="python",
            kernel_type="script",
            is_private=True,
            enable_gpu=True,
            enable_internet=True,
            dataset_sources=[*cfg["dataset_sources"], cfg["assets_id"]],
            competition_sources=[],
            kernel_sources=[],
        )
        atomic_write_json(staging / "kernel-metadata.json", metadata)
        marker = report / "full_visual_submitted.json"
        if not marker.exists():
            output = command(
                [
                    "kernels",
                    "push",
                    "-p",
                    str(staging.resolve()),
                    "--accelerator",
                    cfg["accelerator"],
                    "-t",
                    str(cfg["visual_timeout_seconds"]),
                ],
                report / "full_visual_push.log",
            )
            if "successfully pushed" not in output:
                raise RuntimeError("Full visual job submission not confirmed")
            atomic_write_json(
                marker, dict(resource=cfg["visual_id"], utc=datetime.now(UTC).isoformat())
            )
        resource = cfg["visual_id"]
        if cfg.get("visual_version"):
            resource += f"/{cfg['visual_version']}"
        wait(resource, report, cfg)
        from download_kaggle_output_v41 import download_output

        target = report / f"full-visual-output-v{cfg.get('visual_version', 1)}"
        if not target.exists():
            download_output(resource, target)
        result = json.loads((target / "full_visual_result.json").read_text())
        if result["status"] != "PASS" or result["scope"] != "official_train":
            raise RuntimeError("Invalid full visual result")
        verification = verify_outputs(target, result, preflight_result)
        atomic_write_json(
            report / "completion.json",
            dict(
                status="PASS",
                result=result,
                output_downloaded=True,
                training_started=False,
                manifest_review_complete=False,
                verification=verification,
                local_output=str(target.resolve()),
            ),
        )
        print("Full visual output retrieved", flush=True)
    except Exception as exc:
        atomic_write_json(
            report / "blocker.json",
            dict(
                status="BLOCKED",
                error=f"{type(exc).__name__}: {exc}",
                utc=datetime.now(UTC).isoformat(),
            ),
        )
        raise


if __name__ == "__main__":
    main()
