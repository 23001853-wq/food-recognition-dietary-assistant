"""Offline training and artifact exports. Smoke runs are explicitly ineligible for production."""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
import time
import warnings
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from food_assistant.config import PROJECT_ROOT
from food_assistant.ml.datasets import ManifestDataset, load_manifest_contract, write_json
from food_assistant.ml.hog_cache import CachedHogSplit, load_hog_splits, prepare_cached_fit
from food_assistant.ml.hog_features import extract_hog
from food_assistant.ml.metrics import compute_metrics
from food_assistant.ml.model_factory import create_model
from food_assistant.ml.transforms import build_transform, preprocessing
from food_assistant.utils.process_lock import training_lock


def device_for(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; explicitly choose CPU")
    return torch.device(name)


def accumulation_window(index, batches, accumulation):
    """Use the actual last window size so a partial accumulation is not underweighted."""
    if accumulation < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    start = (index // accumulation) * accumulation
    size = min(accumulation, batches - start)
    return size, (index + 1) % accumulation == 0 or index + 1 == batches


def estimate_hog_peak_bytes(train_rows, validation_rows, feature_count=8100):
    """Estimate a conservative HOG fit peak including scaler and estimator copies.

    This is a planning gate, not a measured peak: it budgets one float32 and two
    float64 train representations, one float32 and one float64 validation
    representation, plus 1 GiB for Python, OS and estimator overhead.
    """
    if min(train_rows, validation_rows, feature_count) < 1:
        raise ValueError("HOG memory estimate dimensions must be positive")
    train_bytes = train_rows * feature_count * (4 + 8 + 8)
    validation_bytes = validation_rows * feature_count * (4 + 8)
    return train_bytes + validation_bytes + 1024**3


def hog_memory_preflight(evidence):
    """Compare the conservative HOG estimator estimate with current free RAM."""
    import psutil

    required = estimate_hog_peak_bytes(
        evidence["split_counts"]["train"], evidence["split_counts"]["val"]
    )
    available = psutil.virtual_memory().available
    return {
        "required_bytes": required,
        "available_bytes": available,
        "ready": available >= required,
    }


def seal_artifact(output):
    checksums = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(output).iterdir())
        if p.is_file() and p.name != "checksum.sha256"
    }
    write_json(Path(output) / "checksum.sha256", checksums)


def export_contract(output, name, run_id, dataset, config, smoke, preproc, pretrained):
    output.mkdir(parents=True, exist_ok=False)
    labels = dataset.labels
    write_json(output / "labels.json", labels)
    mapping = {row["class_key"]: row["class_id"] for row in labels["labels"]}
    write_json(output / "class_to_idx.json", mapping)
    write_json(output / "idx_to_class.json", {str(v): k for k, v in mapping.items()})
    manifest = Path(config["manifest_dir"]) / "dataset_manifest.csv"
    write_json(
        output / "model_config.json",
        {
            "model_name": name,
            "run_id": run_id,
            "num_classes": len(mapping),
            "dataset_version": labels["dataset_version"],
            "smoke_only": smoke or dataset.metadata.get("is_synthetic", False),
            "pretrained": pretrained,
            "trained": False,
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "dataset_root": dataset.metadata["root"],
            "source": dataset.metadata.get("source"),
            "torch_version": torch.__version__,
            "device": "cpu" if name == "hog_svm" else str(device_for(config.get("device", "auto"))),
        },
    )
    write_json(output / "preprocessing.json", preproc)
    (output / "train_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    (output / "source_commit.txt").write_text(
        commit.stdout.strip() or "unavailable", encoding="utf-8"
    )
    changed = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    sources = [
        *PROJECT_ROOT.joinpath("src").rglob("*.py"),
        *PROJECT_ROOT.joinpath("configs").rglob("*.yaml"),
        PROJECT_ROOT / "pyproject.toml",
    ]
    write_json(
        output / "source_state.json",
        {
            "working_tree_dirty": bool(changed.stdout.strip()),
            "file_sha256": {
                str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in sources
            },
        },
    )


def run_training(name):
    parser = argparse.ArgumentParser(description=f"Train {name} offline")
    parser.add_argument("--config", type=Path, default=Path(f"configs/{name}.yaml"))
    parser.add_argument("--manifest-dir", type=Path)
    parser.add_argument("--raw-root", type=Path, help="Local image root for a relocated manifest")
    parser.add_argument("--pretrained-cache", type=Path, help="Existing torch.hub cache directory")
    parser.add_argument("--feature-cache", type=Path, help="Persistent V3 HOG feature chunks")
    parser.add_argument("--run-id")
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Read-only training preflight")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Architecture smoke only; not transfer learning",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-in-place", action="store_true")
    parser.add_argument(
        "--check-batch",
        action="store_true",
        help="One CNN batch or four HOG images only; no checkpoint or training loop",
    )
    parser.add_argument("--head-epochs", type=int)
    parser.add_argument("--fine-tune-epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    if args.resume and name == "hog_svm":
        parser.error("HOG/SVM has no mid-fit resume; use a fresh run after the active fit finishes")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.manifest_dir = args.manifest_dir or Path(config.get("manifest_dir", "data/splits/v1"))
    config["manifest_dir"] = str(args.manifest_dir)
    if args.dry_run:
        if args.raw_root:
            config["raw_root"] = str(args.raw_root.resolve())
        print("DRY_RUN PASS", json.dumps(_validate_training_dry_run(name, config)))
        return
    with training_lock(name, args.output_root):
        started = time.perf_counter()
        cache = args.pretrained_cache or PROJECT_ROOT / "artifacts/pretrained"
        torch.hub.set_dir(str(cache.resolve()))
        cache_hog = name == "hog_svm" and "hog_cache_chunk" in config
        if cache_hog and (not args.raw_root or not args.feature_cache):
            parser.error("Cached HOG requires --raw-root and --feature-cache")
        if config.get("exclusive_training"):
            check_other_training()
        for key in ("head_epochs", "fine_tune_epochs", "batch_size"):
            value = getattr(args, key)
            if value is not None:
                if value < 1:
                    parser.error(f"{key} must be positive")
                config[key] = value
        config["manifest_dir"] = str(args.manifest_dir)
        if args.device:
            config["device"] = args.device
        if name != "hog_svm":
            device_for(config.get("device", "auto"))
        run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,69}", run_id):
            parser.error("run-id must be a safe identifier of at most 70 characters")
        output = args.output_root / name / run_id
        in_place = bool(
            args.resume_in_place
            and args.resume
            and args.resume.parent.resolve() == output.resolve()
        )
        if args.resume_in_place and not in_place:
            parser.error("--resume-in-place requires the run's own resume.pth")
        if output.exists() and not in_place and not args.check_batch:
            parser.error(f"Run folder already exists: {output}. Keep it and choose a new run-id.")
        if in_place and (output / "checksum.sha256").exists():
            parser.error("Completed/sealed runs cannot be overwritten")
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.set_num_threads(2)
        if args.no_pretrained and not args.smoke:
            parser.error("--no-pretrained is allowed only with --smoke")
        limit = 2 if args.smoke else None
        preproc = config if name == "hog_svm" else preprocessing(name)
        for key, filename in (
            ("expected_manifest_sha256", "dataset_manifest.csv"),
            ("expected_labels_sha256", "labels.json"),
        ):
            if (
                config.get(key)
                and hashlib.sha256((args.manifest_dir / filename).read_bytes()).hexdigest()
                != config[key]
            ):
                raise ValueError(f"Frozen input changed: {filename}")
        contract = (
            load_manifest_contract(
                args.manifest_dir, verify_images=False, root_override=args.raw_root
            )
            if config.get("reuse_prepared_audit")
            else None
        )
        if contract and config.get("expected_split_counts") != contract[0]["split_counts"]:
            raise ValueError("Unexpected train/validation/test counts")
        if cache_hog:
            root, labels, rows = load_hog_splits(
                args.manifest_dir, args.raw_root, config, smoke=args.smoke
            )
            train, val = (
                CachedHogSplit(labels, root, rows[split], split, config, args.feature_cache)
                for split in ("train", "val")
            )
        else:
            train = ManifestDataset(
                args.manifest_dir,
                "train",
                None if name == "hog_svm" else build_transform(preproc, True),
                limit,
                root_override=args.raw_root,
                contract=contract,
            )
            val = ManifestDataset(
                args.manifest_dir,
                "val",
                None if name == "hog_svm" else build_transform(preproc),
                limit,
                root_override=args.raw_root,
                contract=contract,
            )
        if config.get("expected_num_classes") is not None:
            if len(train.labels["labels"]) != config["expected_num_classes"]:
                raise ValueError("Unexpected class count for this experiment")
        if config.get("expected_dataset_version") is not None:
            if train.labels["dataset_version"] != config["expected_dataset_version"]:
                raise ValueError("Unexpected dataset version for this experiment")
        if args.resume:
            previous = read_resume_contract(args.resume, name, train, preproc, config)
        else:
            previous = None
        if name != "hog_svm" and not args.no_pretrained and not args.resume:
            require_pretrained_cache(name, config)
        if args.check_batch:
            if name == "hog_svm":
                check_hog_samples(train, val, config)
            else:
                check_batch(name, train, val, config)
            return
        if name == "hog_svm" and config.get("min_available_ram_gib"):
            check_hog_memory(config)
        if not in_place:
            export_contract(
                output,
                name,
                run_id,
                train,
                config,
                args.smoke,
                preproc,
                previous["pretrained"]
                if previous
                else not args.no_pretrained and name != "hog_svm",
            )
        history = []
        if name == "hog_svm":

            def feature_matrix(dataset):
                first, _ = dataset[0]
                matrix = np.empty((len(dataset), len(extract_hog(first, config))), dtype=np.float32)
                for index, (image, _) in enumerate(dataset):
                    matrix[index] = extract_hog(image, config)
                    if (index + 1) % 500 == 0:
                        print(f"HOG features: {index + 1}/{len(dataset)}", flush=True)
                return matrix

            if cache_hog:
                train_x, val_x, scaler = prepare_cached_fit(train, val, config)
                train_y, val_y = train.targets(), val.targets()
            else:
                train_x = feature_matrix(train)
                train_y = [y for _, y in train]
                val_x = feature_matrix(val)
                val_y = [y for _, y in val]
            best_score, best_model = -1, None
            for c in config["c_candidates"]:
                svm = LinearSVC(
                    C=c,
                    random_state=config["seed"],
                    dual=config.get("dual", False),
                    max_iter=config.get("max_iter", 2000),
                    tol=config.get("tol", 0.001),
                )
                model = make_pipeline(scaler if cache_hog else StandardScaler(), svm)
                print(f"Fitting LinearSVC C={c}, dual={config.get('dual', False)}", flush=True)
                fit_started = time.perf_counter()
                with warnings.catch_warnings(record=True) as fit_warnings:
                    warnings.simplefilter("always", ConvergenceWarning)
                    if cache_hog:
                        with threadpool_limits(limits=2):
                            svm.fit(train_x, train_y)
                    else:
                        model.fit(train_x, train_y)
                for warning in fit_warnings:
                    print(f"SVM warning: {warning.message}", flush=True)
                metric = compute_metrics(val_y, model.predict(val_x), len(train.labels["labels"]))
                history.append(
                    {
                        "epoch": len(history),
                        "trial_C": c,
                        "train_loss": "",
                        "val_macro_f1": metric["macro_f1"],
                        "fit_seconds": time.perf_counter() - fit_started,
                        "iterations": int(model[-1].n_iter_),
                        "converged": not any(
                            issubclass(w.category, ConvergenceWarning) for w in fit_warnings
                        ),
                    }
                )
                print(f"C={c}: validation macro-F1={metric['macro_f1']:.4f}", flush=True)
                if metric["macro_f1"] > best_score:
                    best_score, best_model = metric["macro_f1"], model
                    joblib.dump(best_model, output / "best_candidate.joblib")
                write_json(output / "svm_trials.json", history)
                write_history(output / "training_history.csv", history)
            joblib.dump(best_model, output / "model.joblib")
            best_metric = compute_metrics(
                val_y, best_model.predict(val_x), len(train.labels["labels"])
            )
        else:
            device = device_for(config.get("device", "auto"))
            use_amp = device.type == "cuda" and config.get("amp", False)
            accumulation = config.get("gradient_accumulation_steps", 1)
            if not isinstance(accumulation, int) or accumulation < 1:
                raise ValueError("gradient_accumulation_steps must be a positive integer")
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model = create_model(
                name,
                len(train.labels["labels"]),
                pretrained=not args.no_pretrained and args.resume is None,
                hub_weights=True,
            ).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config["head_lr"], weight_decay=config["weight_decay"]
            )
            loader = DataLoader(
                train,
                batch_size=2 if args.smoke else config["batch_size"],
                shuffle=True,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
            validation = DataLoader(
                val,
                batch_size=2 if args.smoke else config["batch_size"],
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
            start_epoch, best_score, stale = 0, -1, 0
            best_metric, best_state = None, None
            if args.resume:
                resume = torch.load(args.resume, map_location="cpu", weights_only=True)
                if (
                    resume["manifest_sha256"]
                    != json.loads((output / "model_config.json").read_text())["manifest_sha256"]
                ):
                    raise ValueError("Resume manifest mismatch")
                model.load_state_dict(resume["model"])
                optimizer.load_state_dict(resume["optimizer"])
                start_epoch, best_score = resume["epoch"] + 1, resume["best_score"]
                best_metric, best_state = resume["best_metric"], resume["best_model"]
                if resume.get("scaler"):
                    scaler.load_state_dict(resume["scaler"])
                history = resume.get("history", [])
                if "torch_rng" in resume:
                    torch.set_rng_state(resume["torch_rng"].cpu())
                    random.setstate(resume["python_rng"])
                    state = resume["numpy_rng"]
                    np.random.set_state(
                        (
                            state[0],
                            np.array(state[1], dtype=np.uint32),
                            state[2],
                            state[3],
                            state[4],
                        )
                    )
                    if device.type == "cuda" and resume.get("cuda_rng"):
                        torch.cuda.set_rng_state_all([state.cpu() for state in resume["cuda_rng"]])
                stale = resume.get("stale", 0)
                if best_state is not None:
                    save_checkpoint(best_state, output / "model.pth")
                del resume
            epochs = 1 if args.smoke else config["head_epochs"] + config["fine_tune_epochs"]
            if start_epoch > epochs or (start_epoch == epochs and best_metric is None):
                raise ValueError("Resume checkpoint is incompatible with configured epochs")
            manifest_sha = json.loads((output / "model_config.json").read_text())["manifest_sha256"]
            if config.get("save_initial_resume") and not args.resume:
                save_checkpoint(
                    cnn_resume_payload(
                        model,
                        optimizer,
                        -1,
                        best_score,
                        best_metric,
                        best_state,
                        scaler,
                        history,
                        stale,
                        manifest_sha,
                        device,
                    ),
                    output / "resume.pth",
                )
            for epoch in range(start_epoch, epochs):
                if stale >= config.get("patience", 5):
                    break
                head_only = epoch < config["head_epochs"] and not args.smoke
                for key, parameter in model.named_parameters():
                    parameter.requires_grad_(
                        not head_only or key.startswith(("fc.", "classifier."))
                    )
                model.train()
                if head_only:
                    # Freeze backbone batch normalization as well as its parameters.
                    for module in model.modules():
                        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                            module.eval()
                for group in optimizer.param_groups:
                    group["lr"] = config["head_lr"] if head_only else config["fine_tune_lr"]
                losses = []
                optimizer.zero_grad(set_to_none=True)
                for batch_index, (images, targets) in enumerate(loader):
                    images = images.to(device, non_blocking=device.type == "cuda")
                    targets = targets.to(device, non_blocking=device.type == "cuda")
                    window, step = accumulation_window(batch_index, len(loader), accumulation)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        loss = torch.nn.functional.cross_entropy(model(images), targets)
                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            "Non-finite training loss; checkpoint not marked trained"
                        )
                    scaler.scale(loss / window).backward()
                    if step:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                    losses.append(loss.item())
                    if len(losses) % config.get("log_interval", 50) == 0:
                        print(
                            f"epoch={epoch} batch={len(losses)}/{len(loader)} "
                            f"loss={loss.item():.4f}",
                            flush=True,
                        )
                truth, predicted = [], []
                model.eval()
                with torch.inference_mode():
                    for images, targets in validation:
                        with torch.amp.autocast(
                            device_type=device.type,
                            enabled=use_amp and config.get("amp_validation", False),
                        ):
                            logits = model(images.to(device))
                        predicted.extend(logits.argmax(1).cpu().tolist())
                        truth.extend(targets.tolist())
                metric = compute_metrics(truth, predicted, len(train.labels["labels"]))
                history.append(
                    {
                        "epoch": epoch,
                        "train_loss": float(np.mean(losses)),
                        "val_macro_f1": metric["macro_f1"],
                    }
                )
                print(
                    f"epoch={epoch} loss={np.mean(losses):.4f} "
                    f"val_macro_f1={metric['macro_f1']:.4f}",
                    flush=True,
                )
                if metric["macro_f1"] > best_score:
                    best_score, stale, best_metric = metric["macro_f1"], 0, metric
                    save_checkpoint(model.state_dict(), output / "model.pth")
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                else:
                    stale += 1
                write_json(output / "metrics_val.json", best_metric)
                write_history(output / "training_history.csv", history)
                save_checkpoint(
                    cnn_resume_payload(
                        model,
                        optimizer,
                        epoch,
                        best_score,
                        best_metric,
                        best_state,
                        scaler,
                        history,
                        stale,
                        manifest_sha,
                        device,
                    ),
                    output / "resume.pth",
                )
                if stale >= config.get("patience", 5):
                    break
        with (output / "training_history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "epoch",
                    "trial_C",
                    "train_loss",
                    "val_macro_f1",
                    "fit_seconds",
                    "iterations",
                    "converged",
                ],
            )
            writer.writeheader()
            writer.writerows(history)
        write_json(output / "metrics_val.json", best_metric)
        metadata = json.loads((output / "model_config.json").read_text())
        metadata.update(trained=True, training_samples=len(train), validation_samples=len(val))
        metadata.update(
            training_seconds=time.perf_counter() - started,
            amp_enabled=name != "hog_svm" and use_amp,
            cuda_version=torch.version.cuda,
        )
        if name != "hog_svm" and device.type == "cuda":
            metadata.update(
                gpu_name=torch.cuda.get_device_name(device),
                peak_gpu_memory_mb=torch.cuda.max_memory_allocated(device) / 2**20,
            )
        write_json(output / "model_config.json", metadata)
        seal_artifact(output)
        print(f"TRAINED {'SMOKE ONLY' if args.smoke else 'CANDIDATE'}: {output}")


def numpy_rng_state():
    state = np.random.get_state()
    return (state[0], state[1].tolist(), int(state[2]), int(state[3]), float(state[4]))


def _validate_training_binding(name, config):
    """Bind a training config to its manifest, labels, dataset version and source evidence."""
    manifest_dir = Path(config["manifest_dir"]).resolve()
    manifest_path = manifest_dir / "dataset_manifest.csv"
    labels_path = manifest_dir / "labels.json"
    metadata_path = manifest_dir / "dataset_metadata.json"
    if not all(path.is_file() for path in (manifest_path, labels_path, metadata_path)):
        raise ValueError("Training manifest directory is incomplete")
    labels_data = json.loads(labels_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    labels = labels_data.get("labels", [])
    version = labels_data.get("dataset_version")
    if config.get("model_name") != name:
        raise ValueError("Training config model_name does not match the requested trainer")
    if not labels or [row.get("class_id") for row in labels] != list(range(len(labels))):
        raise ValueError("Training labels must use contiguous, stable class IDs")
    if version != metadata.get("dataset_version"):
        raise ValueError("Manifest metadata and label dataset versions differ")
    if config.get("expected_num_classes", len(labels)) != len(labels):
        raise ValueError("Training config class count differs from the manifest labels")
    if config.get("expected_dataset_version", version) != version:
        raise ValueError("Training config dataset version differs from the manifest")
    with manifest_path.open("rb") as handle:
        manifest_digest = hashlib.file_digest(handle, "sha256").hexdigest()
    checks = {
        "expected_manifest_sha256": manifest_digest,
        "expected_labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        "expected_source_fingerprint": metadata.get("source_fingerprint"),
        "expected_inventory_sha256": metadata.get("inventory_sha256"),
        "expected_v3_fingerprint": metadata.get("v3_fingerprint"),
    }
    for key, actual in checks.items():
        if key in config and config[key] != actual:
            raise ValueError(f"Training config fingerprint mismatch: {key}")
    return {"manifest_dir": manifest_dir, "metadata": metadata, "labels": labels_data}


def _validate_training_dry_run(name, config):
    """Validate manifest contracts and model output shape without touching training state."""
    binding = _validate_training_binding(name, config)
    manifest_dir = binding["manifest_dir"]
    metadata_path = manifest_dir / "dataset_metadata.json"
    labels_path = manifest_dir / "labels.json"
    manifest_path = manifest_dir / "dataset_manifest.csv"
    if not all(path.is_file() for path in (metadata_path, labels_path, manifest_path)):
        raise ValueError("Training manifest directory is incomplete")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    labels_data = json.loads(labels_path.read_text(encoding="utf-8"))
    labels = labels_data.get("labels", [])
    if not labels or [row.get("class_id") for row in labels] != list(range(len(labels))):
        raise ValueError("Training labels must use contiguous, stable class IDs")
    dataset_version = labels_data.get("dataset_version")
    if dataset_version != metadata.get("dataset_version"):
        raise ValueError("Manifest metadata and label dataset versions differ")
    if config.get("model_name") != name:
        raise ValueError("Training config model_name does not match the requested trainer")
    if config.get("expected_num_classes", len(labels)) != len(labels):
        raise ValueError("Training config class count differs from the manifest labels")
    if config.get("expected_dataset_version", dataset_version) != dataset_version:
        raise ValueError("Training config dataset version differs from the manifest")
    image_root = Path(config.get("raw_root") or manifest_dir / metadata["root"])
    if not image_root.resolve().is_dir():
        raise ValueError("Manifest image root is unavailable")

    mapping = {row["class_id"]: row["class_key"] for row in labels}
    split_counts = Counter()
    split_classes = {split: set() for split in ("train", "val", "test")}
    image_ids = set()
    content_hashes = set()
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required_fields = {
            "image_id",
            "relative_path",
            "class_id",
            "class_key",
            "split",
            "checksum",
            "dataset_version",
        }
        if not required_fields <= set(reader.fieldnames or []):
            raise ValueError("Training manifest schema is incomplete")
        for row in reader:
            split = row["split"]
            class_id = int(row["class_id"])
            relative_path = Path(row["relative_path"])
            digest = row["checksum"]
            if split not in split_classes or mapping.get(class_id) != row["class_key"]:
                raise ValueError("Manifest contains an invalid split or class mapping")
            if row["dataset_version"] != dataset_version:
                raise ValueError("Manifest row dataset version differs from labels")
            if (
                not row["image_id"]
                or row["image_id"] in image_ids
                or relative_path.is_absolute()
                or ".." in relative_path.parts
                or "\\" in row["relative_path"]
            ):
                raise ValueError("Manifest contains duplicate IDs or unsafe image paths")
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest.lower()):
                raise ValueError("Manifest contains an invalid SHA-256 checksum")
            if digest in content_hashes:
                raise ValueError("Manifest contains an exact duplicate image checksum")
            image_ids.add(row["image_id"])
            content_hashes.add(digest)
            split_counts[split] += 1
            split_classes[split].add(row["class_key"])

    expected_counts = metadata.get("split_counts")
    if expected_counts and dict(split_counts) != expected_counts:
        raise ValueError("Manifest split counts differ from published metadata")
    expected_classes = set(mapping.values())
    if any(split_classes[split] != expected_classes for split in split_classes):
        raise ValueError("Every published split must contain the complete class mapping")
    with manifest_path.open("rb") as handle:
        manifest_digest = hashlib.file_digest(handle, "sha256").hexdigest()
    labels_digest = hashlib.sha256(labels_path.read_bytes()).hexdigest()
    expected_digests = {
        "expected_manifest_sha256": manifest_digest,
        "expected_labels_sha256": labels_digest,
        "expected_source_fingerprint": metadata.get("source_fingerprint"),
        "expected_inventory_sha256": metadata.get("inventory_sha256"),
        "expected_v3_fingerprint": metadata.get("v3_fingerprint"),
    }
    for key, actual in expected_digests.items():
        if key in config and config[key] != actual:
            raise ValueError(f"Training config fingerprint mismatch: {key}")

    if name == "hog_svm":
        sample = np.zeros((*config["image_size"][::-1], 3), dtype=np.uint8)
        output_shape = extract_hog(sample, config).shape
    else:
        import gc

        model = create_model(name, len(labels), pretrained=False).cpu().eval()
        crop = preprocessing(name)["crop"]
        with torch.inference_mode():
            output = model(torch.zeros((1, 3, crop, crop), dtype=torch.float32))
        output_shape = tuple(output.shape)
        del output, model
        gc.collect()
        if output_shape != (1, len(labels)):
            raise ValueError("Model output does not match the manifest class count")
    return {
        "dataset_version": dataset_version,
        "class_count": len(labels),
        "split_counts": dict(split_counts),
        "manifest_sha256": manifest_digest,
        "labels_sha256": labels_digest,
        "output_shape": output_shape,
    }


def save_checkpoint(value, target):
    """Atomically save a torch payload and a SHA-256 sidecar for resume validation."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, pending_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".pending", dir=target.parent
    )
    pending = Path(pending_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        with pending.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        os.replace(pending, target)
        write_json(
            target.with_name(target.name + ".sha256.json"),
            {"schema_version": "1.0", "sha256": digest, "complete": True},
        )
    finally:
        pending.unlink(missing_ok=True)


def load_verified_torch_checkpoint(path, map_location="cpu"):
    """Load a checkpoint only when its complete sidecar and payload digest agree."""
    target = Path(path)
    sidecar = target.with_name(target.name + ".sha256.json")
    if not target.is_file() or not sidecar.is_file():
        raise ValueError("Checkpoint is missing or has no completed checksum sidecar")
    evidence = json.loads(sidecar.read_text(encoding="utf-8"))
    if evidence.get("complete") is not True:
        raise ValueError("Checkpoint checksum evidence is incomplete")
    with target.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != evidence.get("sha256"):
        raise ValueError("Checkpoint checksum mismatch")
    return torch.load(target, map_location=map_location, weights_only=True)


def read_resume_contract(checkpoint, name, dataset, preproc, config):
    root = checkpoint.parent
    previous = json.loads((root / "model_config.json").read_text(encoding="utf-8"))
    labels = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    prior_preproc = json.loads((root / "preprocessing.json").read_text(encoding="utf-8"))
    prior_config = yaml.safe_load((root / "train_config.yaml").read_text(encoding="utf-8"))
    if previous["model_name"] != name or labels != dataset.labels or prior_preproc != preproc:
        raise ValueError("Resume architecture, labels or preprocessing mismatch")
    if previous.get("smoke_only"):
        raise ValueError("Smoke checkpoints cannot be resumed into a formal experiment")
    if prior_config["head_epochs"] != config["head_epochs"]:
        raise ValueError("Resume head_epochs must stay fixed; only extend fine_tune_epochs")
    for key in ("batch_size", "seed"):
        if prior_config.get(key) != config.get(key):
            raise ValueError(f"Resume training contract changed: {key}")
    if config.get("strict_resume"):
        for key in (
            "gradient_accumulation_steps",
            "head_lr",
            "fine_tune_lr",
            "weight_decay",
            "amp",
            "expected_manifest_sha256",
            "expected_labels_sha256",
        ):
            if prior_config.get(key) != config.get(key):
                raise ValueError(f"Resume training contract changed: {key}")
    return previous


def check_other_training():
    import psutil

    own = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    active = []
    names = {"train_hog_svm.py", "train_resnet18.py", "train_efficientnet_b0.py"}
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            if process.pid not in own and any(
                Path(arg).name in names for arg in process.info["cmdline"] or []
            ):
                active.append(process.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if active:
        raise RuntimeError(f"Another model training is running; wait for PIDs {active}")


def require_pretrained_cache(name, config):
    if not config.get("require_cached_pretrained"):
        return
    from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights

    weights = (
        EfficientNet_B0_Weights.IMAGENET1K_V1
        if name == "efficientnet_b0"
        else ResNet18_Weights.IMAGENET1K_V1
    )
    filename = weights.url.rsplit("/", 1)[-1]
    path = Path(torch.hub.get_dir()) / "checkpoints" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained cache missing: {path}; no automatic download")
    expected = filename.rsplit("-", 1)[-1].split(".")[0]
    if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(expected):
        raise ValueError("Pretrained ImageNet cache checksum mismatch")


def cnn_resume_payload(
    model, optimizer, epoch, score, metric, best, scaler, history, stale, digest, device
):
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_score": score,
        "best_metric": {k: float(v) for k, v in metric.items()} if metric else None,
        "best_model": best,
        "scaler": scaler.state_dict(),
        "history": history,
        "stale": stale,
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "numpy_rng": numpy_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "manifest_sha256": digest,
    }


def write_history(path, history):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "trial_C",
                "train_loss",
                "val_macro_f1",
                "fit_seconds",
                "iterations",
                "converged",
            ],
        )
        writer.writeheader()
        writer.writerows(history)


def check_batch(name, train, val, config):
    """One disposable fine-tuning update; no validation/test pass or checkpoint export."""
    device = device_for(config["device"])
    if device.type != "cuda":
        raise ValueError("GPU preflight requires CUDA")
    pointer = PROJECT_ROOT / "artifacts/production/current.json"
    before = hashlib.sha256(pointer.read_bytes()).hexdigest()
    classes = len(train.labels["labels"])
    model = create_model(name, classes, pretrained=True, hub_weights=True).to(device).train()
    loader = DataLoader(
        train,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config.get("num_workers", 0),
        pin_memory=True,
    )
    images, targets = next(iter(loader))
    assert images.shape == (config["batch_size"], 3, 224, 224)
    assert targets.min() >= 0 and targets.max() < 101
    images, targets = images.to(device), targets.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["fine_tune_lr"], weight_decay=config["weight_decay"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"])
    torch.cuda.reset_peak_memory_stats(device)
    with torch.amp.autocast("cuda", enabled=config["amp"]):
        outputs = model(images)
        loss = torch.nn.functional.cross_entropy(outputs, targets)
    assert outputs.shape == (config["batch_size"], 101) and torch.isfinite(loss)
    scaler.scale(loss / config["gradient_accumulation_steps"]).backward()
    scaler.unscale_(optimizer)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize(device)
    assert before == hashlib.sha256(pointer.read_bytes()).hexdigest()
    report = {
        "status": "PASS",
        "model": name,
        "classes": len(train.labels["labels"]),
        "dataset_version": train.labels["dataset_version"],
        "training_samples": len(train),
        "validation_samples": len(val),
        "GPU": torch.cuda.get_device_name(device),
        "batch_size": config["batch_size"],
        "output_shape": list(outputs.shape),
        "label_ids": targets.cpu().tolist(),
        "amp_dtype": str(outputs.dtype),
        "gradient_accumulation_steps": config["gradient_accumulation_steps"],
        "effective_batch_size": config["batch_size"] * config["gradient_accumulation_steps"],
        "loss": float(loss.detach()),
        "peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / 2**20,
        "pretrained": "ImageNet cached weights",
        "training_batches_executed": 1,
        "optimizer_steps": 1,
        "validation_or_test_evaluated": False,
        "checkpoint_saved": False,
        "production_pointer_unchanged": True,
    }
    directory = PROJECT_ROOT / config["report_root"] / name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"preflight_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}.json"
    write_json(path, report)
    print(json.dumps(report, indent=2), flush=True)
    print(f"One-batch report: {path}", flush=True)


def check_hog_memory(config):
    import psutil

    available = psutil.virtual_memory().available / 2**30
    required = config["min_available_ram_gib"]
    if available < required:
        raise RuntimeError(
            f"HOG/SVM needs at least {required} GiB available RAM; currently "
            f"{available:.2f} GiB. Close memory-heavy apps, then retry. No fit started."
        )


def check_hog_samples(train, val, config):
    """Validate real image features and all class IDs, without fitting SVM."""
    matrix = np.stack([extract_hog(train[i][0], config) for i in range(4)])
    all_ids = sorted({int(row["class_id"]) for row in train.rows})
    assert all_ids == list(range(101))
    assert sorted({int(row["class_id"]) for row in val.rows}) == all_ids
    assert matrix.shape == (4, 1764) and np.isfinite(matrix).all()
    assert train.labels == val.labels
    report = {
        "status": "PASS",
        "model": "hog_svm",
        "classes": len(all_ids),
        "dataset_version": train.labels["dataset_version"],
        "training_samples": len(train),
        "validation_samples": len(val),
        "image_size": config["image_size"],
        "feature_shape": list(matrix.shape),
        "class_ids": all_ids,
        "training_performed": False,
        "test_images_opened": 0,
        "checkpoint_saved": False,
        "full_fit_min_available_ram_gib": config["min_available_ram_gib"],
    }
    path = PROJECT_ROOT / config["report_root"] / "hog_svm"
    path.mkdir(parents=True, exist_ok=True)
    target = path / f"preflight_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}.json"
    write_json(target, report)
    print(json.dumps(report, indent=2), flush=True)
    print(f"HOG preflight report: {target}", flush=True)
