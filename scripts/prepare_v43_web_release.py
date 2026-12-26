"""Package the frozen, tested v4.3 classifier as a separate checksummed web release."""

import json
import tempfile
from pathlib import Path

import torch

from food_assistant.config import PROJECT_ROOT
from food_assistant.ml.train_utils import load_verified_torch_checkpoint
from food_assistant.v41.inventory import digest

SETTINGS = PROJECT_ROOT / "configs/v43/web.json"
METRICS = ("top1_accuracy", "macro_precision", "macro_recall", "macro_f1", "top5_accuracy")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(root=PROJECT_ROOT, cfg=None):
    """Check the evidence chain and publish once; later calls verify the existing release."""
    cfg = cfg or read(SETTINGS)
    demo, final = read(root / cfg["demo"]), read(root / cfg["final_test"])
    run, reports = root / final["run"] / "run", root / final["output"]
    results = {split: read(reports / f"{split}_metrics.json") for split in ("val", "test")}
    if (
        digest(run / "best.pth") != final["best_sha256"]
        or demo["best_sha256"] != final["best_sha256"]
        or any(r["binding"]["best_sha256"] != final["best_sha256"] for r in results.values())
    ):
        raise ValueError("Model differs from the one scored on Test")
    model_cfg = read(run / "config.json")
    catalog = read(root / cfg["labels"])["labels"]
    if [row["class_key"] for row in catalog] != model_cfg["labels"]:
        raise ValueError("Web catalog does not match the model classes")

    selector = f"{model_cfg['model']}/{cfg['run_id']}"
    output = root / cfg["output"]
    if output.exists():
        release = output / "models" / selector
        hashes = read(release / "checksum.sha256")
        if read(output / "current.json")["artifact"] != selector or any(
            digest(release / name) != value for name, value in hashes.items()
        ):
            raise ValueError("Existing web release changed")
        if read(release / "model_config.json")["source_sha256"] != final["best_sha256"]:
            raise ValueError("Existing web release holds another model")
        return output

    labels = [
        dict(
            class_id=index,
            class_key=row["class_key"],
            display_name_en=row["display_name_en"],
            display_name_vi=row["display_name_vi"] or row["display_name_en"].capitalize(),
        )
        for index, row in enumerate(catalog)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".v43-deployment-") as scratch:
        staged = Path(scratch) / "release"
        release = staged / "models" / selector
        release.mkdir(parents=True)
        torch.save(load_verified_torch_checkpoint(run / "best.pth")["model"], release / "model.pth")
        write(
            release / "model_config.json",
            dict(
                model_name=model_cfg["model"],
                run_id=cfg["run_id"],
                dataset_version=cfg["dataset_version"],
                num_classes=len(labels),
                trained=True,
                smoke_only=False,
                pretrained=True,
                suggestions=demo["top_k"],
                confident_from=demo["confident_from"],
                denoise_if_needed=True,
                explains=True,
                source_sha256=final["best_sha256"],
                manifest_sha256=final["manifest_sha256"],
            ),
        )
        version = cfg["dataset_version"]
        write(release / "labels.json", dict(dataset_version=version, labels=labels))
        write(release / "class_to_idx.json", {row["class_key"]: row["class_id"] for row in labels})
        write(release / "idx_to_class.json", {row["class_id"]: row["class_key"] for row in labels})
        write(release / "preprocessing.json", model_cfg["preprocessing"])
        for split, result in results.items():
            summary = {key: result[key] for key in METRICS}
            write(
                release / f"metrics_{split}.json",
                dict(split=split, sample_count=result["sample_count"], **summary),
            )
        write(release / "checksum.sha256", {p.name: digest(p) for p in sorted(release.iterdir())})
        write(staged / "current.json", dict(artifact=selector, reason=final["selection"]))
        staged.rename(output)
    return output


if __name__ == "__main__":
    print(prepare())
