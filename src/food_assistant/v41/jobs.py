"""Execute V4.1 Kaggle jobs against explicit mounted packages or local smoke fixtures."""

import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from PIL import Image
from torchvision import transforms as T

from food_assistant.data_pipeline.atomic import atomic_write_csv, atomic_write_json
from food_assistant.ml.transforms import preprocessing

from .inventory import canonical, digest, official
from .manifest import fingerprint
from .masks import FOOD, IGNORE, extract, measures

STAGES = (
    "preflight",
    "visual_cleaning",
    "rgb_baseline",
    "pseudo_mask_pilot",
    "pseudo_mask_generation",
    "segmentation_training",
    "food_region_extraction",
    "classification_training",
    "evaluation",
    "export",
)
MOUNTS = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def _json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def _load(path):
    return json.loads(_json(path))


def _inside(base, name):
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"Path outside mounted directory: {name}")
    return path


def _locate(base, name):
    matches = list(base.rglob(name))
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} in {base}, found {len(matches)}")
    return matches[0]


def _check_images(rows, train):
    ids = [r["image_id"] for r in rows]
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(train):
        raise ValueError("Expected unique official Train IDs")
    if any(r["relative_path"] != f"images/{r['image_id']}.jpg" for r in rows):
        raise ValueError("Image ID and path mismatch")


def _manifest(folder, train, smoke, policy="official"):
    path = folder / "manifest.json"
    meta = _load(folder / "evidence.json")
    records = _load(path)
    if meta.get("manifest_sha256") != digest(path) and (
        meta.get("manifest_fingerprint") != fingerprint(records)
    ):
        raise ValueError("Manifest integrity failure")
    if meta.get("split_policy", "official") != policy:
        raise ValueError("Manifest split policy must be selected explicitly")
    if len({r["image_id"] for r in records}) != len(records):
        raise ValueError("Repeated manifest ID")
    if not smoke and meta.get("status") != "HUMAN_VERIFIED":
        raise ValueError("Provisional manifest is only eligible for smoke runs")
    if any(r["split"] not in {"train", "val", "test"} for r in records):
        raise ValueError("Unknown split")
    rows = [r for r in records if r["split"] != "test"]
    _check_images(rows, train)
    return rows


def _pilot_gate(cfg):
    proof = Path(cfg["pilot_evidence"])
    if not proof.is_file() or digest(proof) != cfg["pilot_sha256"]:
        raise ValueError("Pilot proof missing or changed")
    gate = _load(proof)
    if gate.get("status") != "PASS" or gate.get("reference") not in {"manual", "human_verified"}:
        raise ValueError("Independent pilot evidence required")
    if not gate.get("metrics") or not gate.get("annotation_fingerprint"):
        raise ValueError("Incomplete pilot evidence")


def _grounded(cfg, train, out, expand):
    from .segmentation import GroundedMasks, save_evidence

    if expand:
        _pilot_gate(cfg)
    ids = cfg["development_ids"]
    if expand:
        rows = _manifest(Path(cfg["manifest"]), train, False)
        permitted = {r["image_id"] for r in rows if r["split"] == "train"}
        ids = _load(cfg["generation_ids"])
    else:
        permitted = set(train)
        if len(ids) > cfg["pilot_limit"]:
            raise ValueError("Pilot size exceeds budget")
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= permitted:
        raise ValueError("Invalid image selection")
    model = GroundedMasks(cfg["detector"], cfg["sam"], device=cfg["device"])
    results = []
    for key in ids:
        rgb = _read_rgb(
            Path(cfg["raw"]), dict(relative_path="images/" + key + ".jpg", checksum=train[key])
        )
        boxes, mask = model.predict(rgb, cfg["prompt"], cfg["box_threshold"], cfg["text_threshold"])
        folder = out / key
        item = save_evidence(rgb, boxes, mask, model.scores, folder)
        results.append(
            dict(
                image_id=key,
                mask_path=f"{key}/mask.png",
                mask_checksum=digest(folder / "mask.png"),
                **item,
            )
        )
        atomic_write_json(out / "pseudo.json", results)
    return out


def _input_transform(cfg):
    contract = preprocessing(cfg["model"])
    return T.Compose(
        [
            T.Resize((cfg["side"], cfg["side"])),
            T.ToTensor(),
            T.Normalize(contract["mean"], contract["std"]),
        ]
    )


def _read_rgb(raw, row):
    path = _inside(raw, row["relative_path"])
    if digest(path) != row["checksum"]:
        raise ValueError("Image changed")
    return canonical(path.read_bytes())


def _segment(cfg, rows, out):
    from .segmentation import checkpoint, create_segmenter, predict, resume, train_step

    _pilot_gate(cfg)
    from food_assistant.ml.train_utils import load_verified_torch_checkpoint

    folder = Path(cfg["annotations"])
    annotations = _load(folder / "annotations.json")
    by_id = {r["image_id"]: r for r in rows}
    groups = {s: [] for s in ("train", "val")}
    seen = set()
    for ann in annotations:
        row = by_id[ann["image_id"]]
        if row["image_id"] in seen or ann["split"] != row["split"]:
            raise ValueError("Annotation split mismatch")
        seen.add(row["image_id"])
        if ann["review"] != "accepted" or ann["source"] not in {"manual", "human_verified"}:
            raise ValueError("Only accepted masks are usable")
        if digest(_inside(folder, ann["mask_path"])) != ann["mask_checksum"]:
            raise ValueError("Mask changed")
        groups[row["split"]].append((row, ann))
    batch = cfg["seg_batch"]
    if batch < 2 or len(groups["train"]) < 2 or not groups["val"]:
        raise ValueError("DeepLab requires training batches >=2 and independent validation")
    binding = fingerprint(
        [
            annotations,
            rows,
            cfg["side"],
            cfg["seg_lr"],
            batch,
            cfg["threshold"],
            cfg["seed"],
            cfg["pilot_sha256"],
        ]
    )
    torch.manual_seed(cfg["seed"])
    model = create_segmenter().to(cfg["device"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["seg_lr"])
    start = 0
    history = []
    if cfg.get("resume_from"):
        previous = Path(cfg["resume_from"])
        start = resume(previous / "last.pth", model, optimizer, binding)
        history = _load(previous / "history.json")
        if len(history) != start:
            raise ValueError("Checkpoint and history diverged")
        if load_verified_torch_checkpoint(previous / "best.pth")["binding"] != binding:
            raise ValueError("Previous best binding mismatch")
        for name in ("best.pth", "best.pth.sha256.json"):
            shutil.copy2(previous / name, out / name)
    transform = _input_transform(cfg)

    def sample(pair):
        row, ann = pair
        image = _read_rgb(Path(cfg["raw"]), row)
        with Image.open(_inside(folder, ann["mask_path"])) as mask:
            if image.size != mask.size or not np.isin(np.asarray(mask), [0, 1, 2, 3, IGNORE]).all():
                raise ValueError("Mask geometry or label mismatch")
            target = mask.resize((cfg["side"], cfg["side"]), Image.Resampling.NEAREST)
            y = np.asarray(target)
            binary = np.where(y == IGNORE, IGNORE, y == FOOD).astype("int64")
        return transform(image), torch.from_numpy(binary)

    for epoch in range(start, cfg["seg_epochs"]):
        ordered = torch.randperm(len(groups["train"])).tolist()
        losses = []
        for index in range(0, len(ordered), batch):
            selection = ordered[index : index + batch]
            if len(selection) == 1:
                selection.append(ordered[0])
            x, y = zip(*(sample(groups["train"][i]) for i in selection), strict=True)
            losses.append(
                train_step(
                    model,
                    optimizer,
                    torch.stack(x).to(cfg["device"]),
                    torch.stack(y).to(cfg["device"]),
                )
            )
        scores = []
        for row, ann in groups["val"]:
            image = _read_rgb(Path(cfg["raw"]), row)
            pred = (
                predict(
                    model,
                    transform(image)[None].to(cfg["device"]),
                    image.size[::-1],
                    cfg["threshold"],
                )[0]
                .cpu()
                .numpy()
            )
            with Image.open(_inside(folder, ann["mask_path"])) as truth:
                scores.append(measures(truth, pred))
        ious = [s["iou"] for s in scores if s["iou"] is not None]
        if not ious:
            raise ValueError("No valid food IoU denominators")
        score = float(np.mean(ious))
        if not history or score > max(r["iou"] for r in history):
            checkpoint(out / "best.pth", model, optimizer, epoch + 1, binding)
        history.append(dict(epoch=epoch + 1, loss=float(np.mean(losses)), iou=score))
        checkpoint(out / "last.pth", model, optimizer, epoch + 1, binding)
        atomic_write_json(out / "history.json", history)
        atomic_write_json(out / "validation.json", scores)
    if not history:
        raise ValueError("Empty training budget")
    model.load_state_dict(load_verified_torch_checkpoint(out / "best.pth")["model"])
    atomic_write_json(
        out / "segmenter.json",
        dict(
            binding=binding,
            best=digest(out / "best.pth"),
            side=cfg["side"],
            threshold=cfg["threshold"],
            manifest=fingerprint(rows),
        ),
    )
    return out


def _regions(cfg, rows, out):
    from food_assistant.ml.train_utils import load_verified_torch_checkpoint

    from .segmentation import create_segmenter, predict

    folder = Path(cfg["segmenter"])
    meta = _load(folder / "segmenter.json")
    state = load_verified_torch_checkpoint(folder / "best.pth")
    if (
        meta["best"] != digest(folder / "best.pth")
        or state["binding"] != meta["binding"]
        or (meta["manifest"] != fingerprint(rows))
    ):
        raise ValueError("Incompatible segmenter")
    model = create_segmenter().to(cfg["device"])
    model.load_state_dict(state["model"])
    transform = _input_transform(dict(cfg, side=meta["side"]))
    result = []
    for row in rows:
        image = _read_rgb(Path(cfg["raw"]), row)
        mask = (
            predict(
                model, transform(image)[None].to(cfg["device"]), image.size[::-1], meta["threshold"]
            )[0]
            .cpu()
            .numpy()
        )
        dest = out / (row["image_id"] + ".png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(dest)
        _, box, status = extract(image, mask, cfg["region"])
        result.append(
            dict(
                image_id=row["image_id"],
                mask_path=dest.relative_to(out).as_posix(),
                mask_source="predicted",
                mask_checksum=digest(dest),
                box=box,
                status=status,
            )
        )
    atomic_write_json(
        out / "processed.json",
        dict(manifest=fingerprint(rows), segmenter=meta["best"], masks=result),
    )
    return out


def _cnn(cfg, rows, out, baseline):
    from .training import run

    model = "efficientnet_b0" if baseline else cfg["model"]
    if model not in {"efficientnet_b0", "mobilenet_v3_large", "resnet50"}:
        raise ValueError("Unsupported comparison architecture")
    region = {"mode": "rgb"} if baseline else cfg["region"]
    manifest_id = fingerprint(rows)
    if cfg["smoke"]:
        rows = [
            r
            for split in ("train", "val")
            for r in sorted(
                (r for r in rows if r["split"] == split),
                key=lambda r: fingerprint([cfg["seed"], r["image_id"]]),
            )[: cfg["sample_per_split"]]
        ]
    segmenter = None
    if region["mode"] != "rgb":
        directory = Path(cfg["processed"])
        processed = _load(directory / "processed.json")
        if processed["manifest"] != manifest_id:
            raise ValueError("Different segmentation input manifest")
        segmenter = processed["segmenter"]
        masks = {m["image_id"]: m for m in processed["masks"]}
        if len(masks) != len(processed["masks"]):
            raise ValueError("Duplicate mask")
        for row in rows:
            mask = masks[row["image_id"]]
            row.update(
                mask_path=str(_inside(directory, mask["mask_path"])),
                mask_source=mask["mask_source"],
                mask_checksum=mask["mask_checksum"],
            )
    csv_path = out / "trainval.csv"
    atomic_write_csv(csv_path, rows, sorted(set().union(*(r.keys() for r in rows))))
    options = {
        k: cfg[k]
        for k in (
            "raw",
            "epochs",
            "batch",
            "lr",
            "seed",
            "patience",
            "workers",
            "device",
            "amp",
            "smoke",
            "pretrained",
        )
    }
    options.update({k: cfg[k] for k in ("schedule", "label_smoothing") if cfg.get(k)})
    options.update(
        manifest=str(csv_path),
        output=str(out / "run"),
        model=model,
        region=region,
        preprocessing=preprocessing(model),
        manifest_id=manifest_id,
        segmenter=segmenter,
        labels=_json(Path(cfg["raw"]) / "meta/classes.txt").splitlines(),
    )
    if cfg["split_policy"] == "regrouped":
        release = Path(cfg["manifest"]) / "manifest.json"
        options.update(split_manifest=str(release), split_manifest_sha256=digest(release))
    if options["pretrained"]:
        options["weights"] = cfg["cnn_weights"][model]
    if not cfg["smoke"]:
        if not options["pretrained"]:
            raise ValueError("Provide approved pretrained weights for formal comparisons")
        options["frozen_manifest"] = digest(csv_path)
    if cfg.get("resume_from"):
        shutil.copytree(Path(cfg["resume_from"]), out / "run")
    return run(options, resume=bool(cfg.get("resume_from")))


def _compare(cfg, out):
    protocol = None
    results = []
    for name in cfg["runs"]:
        folder = Path(name)
        artifact = _load(folder / "export.json")
        checks = artifact["checksums"]
        if not {"config.json", "best.pth", "metrics.json", "history.json"} <= set(checks) or any(
            digest(_inside(folder, key)) != value for key, value in checks.items()
        ):
            raise ValueError("Unverified classifier export")
        saved = _load(folder / "config.json")
        shared = {
            key: saved[key]
            for key in (
                "manifest_id",
                "segmenter",
                "labels",
                "region",
                "smoke",
                "seed",
                "epochs",
                "batch",
                "patience",
                "pretrained",
                "lr",
            )
        }
        shared.update({key: saved.get(key) for key in ("schedule", "label_smoothing")})
        if saved["smoke"] or shared["region"]["mode"] != "rgb":
            shared["csv"] = digest(folder.parent / "trainval.csv")
        else:
            shared["csv"] = saved["frozen_manifest"]
        if protocol is not None and shared != protocol:
            raise ValueError("Cannot compare different protocols")
        protocol = shared
        metrics = _load(folder / "metrics.json")
        history = _load(folder / "history.json")
        score = metrics["macro_f1"]
        if not 0 <= score <= 1 or score != max(r["macro_f1"] for r in history):
            raise ValueError("Best checkpoint metric mismatch")
        results.append(
            dict(
                model=saved["model"],
                macro_f1=score,
                accuracy=metrics["top1_accuracy"],
                run=name,
                best=checks["best.pth"],
            )
        )
    if not results:
        raise ValueError("No exported runs mounted")
    results.sort(key=lambda row: row["macro_f1"], reverse=True)
    atomic_write_json(
        out / "validation.json",
        dict(
            scope="validation",
            smoke=protocol["smoke"],
            ranking=results,
            protocol=fingerprint(protocol),
        ),
    )
    return out


def _visual(root, data, cfg, out):
    from .index import load_index, save_index
    from .kaggle import execute

    spec = _load(root / "configs/v41/visual.json")
    weights = Path(cfg["weights"]) if cfg.get("weights") else _locate(MOUNTS, spec["sscd"]).parent
    if cfg.get("resume_from"):
        old = Path(cfg["resume_from"])
        shutil.copytree(old, out / old.name, ignore=shutil.ignore_patterns("faiss", "*.lock"))
    folder = execute("VISUAL", root, data, weights, out)
    ids = [row["image_id"] for row in _load(folder / "review.json")["rows"]]
    batches = []
    for shard in sorted(folder.glob("*.npz")):
        with np.load(shard) as saved:
            batches.append(saved["copy"])
    index = save_index(folder / "faiss", ids, np.vstack(batches), spec["sscd_hash"])
    load_index(index, spec["sscd_hash"])
    return folder


def _inventory(data, train, refs):
    folder = data / "inventory"
    state = _load(folder / "state.json")
    if state["sample"] or not state["complete"] or state["scope"] != "train":
        raise ValueError("Incomplete inventory")
    hashes = {}
    for name, expected in state["files"].items():
        path = _inside(folder, name)
        if digest(path) != expected:
            raise ValueError("Inventory shard changed")
        for row in _load(path):
            hashes[row["image_id"]] = row["file_hash"]
    if hashes.keys() != set(train) or any(hashes[i] != h for i, h in refs.items()):
        raise ValueError("Inventory mismatch")
    return hashes


def _dispatch(stage, root, cfg, out, report):
    from .kaggle import verify

    report["source"] = verify(root)["fingerprint"]
    if stage == "evaluation":
        return _compare(cfg, out)
    if stage == "export":
        from .training import export

        shutil.copytree(cfg["run"], out / "run")
        return export(out / "run")
    data = (
        Path(cfg["data"]) if cfg.get("data") else _locate(MOUNTS, "inventory/state.json").parents[1]
    )
    cfg.update(raw=str(data / "raw"), v3=str(data / "v3"))
    train, refs = official(cfg)
    report.update(data=str(data), train=len(train))
    if stage == "preflight":
        from .kaggle import preflight

        spec = _load(root / "configs/v41/visual.json")
        weights = (
            Path(cfg["weights"]) if cfg.get("weights") else _locate(MOUNTS, spec["sscd"]).parent
        )
        preflight(root, data, weights, out)
        report.update(weights=str(weights), inventory=digest(data / "inventory/state.json"))
        return out
    if stage == "visual_cleaning":
        return _visual(root, data, cfg, out)
    refs = _inventory(data, train, refs)
    if stage.startswith("pseudo_mask_"):
        return _grounded(cfg, refs, out, stage == "pseudo_mask_generation")
    path = Path(cfg["manifest"]) if cfg.get("manifest") else _locate(MOUNTS, "manifest.json").parent
    policy = cfg["split_policy"]
    if policy == "regrouped":
        with (data / "v3/test.csv").open(newline="", encoding="utf-8") as stream:
            refs.update({r["image_id"]: r["checksum"] for r in csv.DictReader(stream)})
        cfg["manifest"] = str(path)
    rows = _manifest(
        path,
        refs if policy == "regrouped" else train,
        cfg["smoke"] and stage in {"rgb_baseline", "classification_training"},
        policy,
    )
    if any(r["checksum"] != refs[r["image_id"]] for r in rows):
        raise ValueError("Manifest and V3 checksums diverged")
    report.update(manifest=digest(path / "manifest.json"), rows=len(rows))
    if stage == "segmentation_training":
        return _segment(cfg, rows, out)
    if stage == "food_region_extraction":
        return _regions(cfg, rows, out)
    return _cnn(cfg, rows, out, stage == "rgb_baseline")


def run_job(stage: str, root: Path, config: dict, output: Path) -> dict:
    """Execute one isolated notebook stage and persist an auditable success or failure record."""
    if stage not in STAGES:
        raise ValueError(stage)
    if MOUNTS.is_dir() and not output.resolve().is_relative_to(WORK.resolve()):
        raise ValueError("Output must be under Kaggle working")
    cfg = {
        **_load(root / "configs/v41/local.json"),
        **_load(root / "configs/v41/jobs.json"),
        **config,
    }
    gpu = torch.cuda.is_available()
    if cfg["device"] == "auto":
        cfg["device"] = "cuda" if gpu else "cpu"
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        stage=stage,
        gpu=torch.cuda.get_device_name() if gpu else None,
        vram=torch.cuda.get_device_properties(0).total_memory if gpu else None,
        ram=psutil.virtual_memory().available,
        free=shutil.disk_usage(output).free,
        torch=str(torch.__version__),
        config=fingerprint(cfg),
        persistence="UNVERIFIED",
    )
    try:
        if (
            stage not in {"preflight", "evaluation", "export"}
            and cfg["device"] == "cuda"
            and not gpu
        ):
            raise RuntimeError("Requested GPU unavailable")
        if stage == "visual_cleaning" and not gpu:
            raise RuntimeError("Full cleaning requires a Kaggle GPU")
        if report["free"] < cfg["minimum_free_bytes"]:
            raise RuntimeError("Insufficient working space")
        result = _dispatch(stage, root, cfg, output, report)
        report.update(status="PASS", result=str(result))
        return report
    except Exception as exc:
        report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report.update(
            seconds=time.monotonic() - started,
            rss=psutil.Process().memory_info().rss,
            output_bytes=sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
        )
        atomic_write_json(output / "run_report.json", report)
