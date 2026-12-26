"""Binary segmentation and grounded pseudo-mask adapters."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.inventory import canonical, digest
from food_assistant.v41.masks import IGNORE, raster


def load_manual(folder, image_id, size):
    """Verify saved pixels and polygon geometry before restoring an annotation."""
    folder = Path(folder)
    record = json.loads((folder / "annotation.json").read_text())
    if record["image_id"] != image_id or digest(folder / "mask.png") != record["sha256"]:
        raise ValueError("Annotation binding mismatch")
    with Image.open(folder / "mask.png") as mask:
        if mask.size != size or not np.array_equal(
            np.asarray(mask), np.asarray(raster(size, record["polygons"]))
        ):
            raise ValueError("Annotation geometry mismatch")
    return record["polygons"]


def create_segmenter():
    """Construct DeepLabV3 without implicit downloads or inherited semantic labels."""
    from torchvision.models.segmentation import deeplabv3_resnet50

    return deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=2, aux_loss=False)


def binary_loss(logits, target, dice_weight=1.0):
    """Ignore ambiguous pixels in both CE and soft Dice; reject all-ignore batches."""
    valid = target != IGNORE
    if (
        not valid.any()
        or not torch.isin(target, torch.tensor([0, 1, IGNORE], device=target.device)).all()
    ):
        raise ValueError("Invalid binary target")
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
    probability = logits.softmax(1)[:, 1] * valid
    truth = (target == 1).to(logits.dtype)
    smooth = torch.finfo(logits.dtype).eps
    dice = 1 - (2 * (probability * truth).sum() + smooth) / (
        probability.sum() + truth.sum() + smooth
    )
    return ce + dice_weight * dice


def train_step(model, optimizer, images, targets, dice_weight=1.0):
    """Perform one supervised update with finite-loss validation."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = binary_loss(model(images)["out"], targets, dice_weight)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def checkpoint(path, model, optimizer, epoch, binding):
    """Persist training state through the existing atomic checkpoint writer."""
    from food_assistant.ml.train_utils import save_checkpoint

    save_checkpoint(
        dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            epoch=epoch,
            binding=binding,
            rng=torch.get_rng_state(),
        ),
        Path(path),
    )


def resume(path, model, optimizer, binding):
    """Reject incompatible lineage before changing model or optimizer state."""
    from food_assistant.ml.train_utils import load_verified_torch_checkpoint

    state = load_verified_torch_checkpoint(path)
    if state["binding"] != binding:
        raise ValueError("Segmentation lineage mismatch")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    return state["epoch"]


@torch.inference_mode()
def predict(model, tensor, size, threshold):
    """Resize probabilities to original geometry before thresholding."""
    if not 0 < threshold < 1:
        raise ValueError("Threshold outside unit interval")
    model.eval()
    logits = model(tensor)["out"]
    probability = F.interpolate(logits, size=size, mode="bilinear", align_corners=False).softmax(1)[
        :, 1
    ]
    return (probability >= threshold).to(torch.uint8)


class GroundedMasks:
    """Lazy Transformers adapter for class-agnostic Grounding DINO and SAM."""

    def __init__(self, detector_path, sam_path, device="cpu", local_files_only=True):
        """Load explicit checkpoints, with network disabled by default."""
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            SamModel,
            SamProcessor,
        )

        self.device = device
        self.processor = AutoProcessor.from_pretrained(
            detector_path, local_files_only=local_files_only
        )
        self.detector = (
            AutoModelForZeroShotObjectDetection.from_pretrained(
                detector_path, local_files_only=local_files_only
            )
            .to(device)
            .eval()
        )
        self.sam_processor = SamProcessor.from_pretrained(
            sam_path, local_files_only=local_files_only
        )
        self.sam = (
            SamModel.from_pretrained(sam_path, local_files_only=local_files_only).to(device).eval()
        )

    @torch.inference_mode()
    def predict(self, image, prompt, box_threshold, text_threshold):
        """Return boxes and union of SAM masks selected by predicted IoU per box."""
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        detections = self.processor.post_process_grounded_object_detection(
            self.detector(**inputs),
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        boxes = detections["boxes"].cpu().tolist()
        self.scores = detections["scores"].cpu().tolist()
        if not boxes:
            return boxes, np.zeros(image.size[::-1], dtype=np.uint8)
        sam_inputs = self.sam_processor(images=image, input_boxes=[boxes], return_tensors="pt").to(
            self.device
        )
        output = self.sam(**sam_inputs)
        masks = self.sam_processor.image_processor.post_process_masks(
            output.pred_masks.cpu(),
            sam_inputs["original_sizes"].cpu(),
            sam_inputs["reshaped_input_sizes"].cpu(),
        )[0]
        selected = output.iou_scores[0].argmax(-1).cpu()
        union = torch.stack([masks[i, index] for i, index in enumerate(selected)]).any(0)
        return boxes, union.numpy().astype(np.uint8)


def save_evidence(image, boxes, mask, scores, output: Path) -> dict:
    """Save original geometry and labeled preview images. Masks have discrete IDs 0/1."""
    pixels = np.asarray(mask)
    if pixels.shape != image.size[::-1] or not np.isin(pixels, [0, 1]).all():
        raise ValueError("Invalid mask geometry or labels")
    if len(boxes) != len(scores):
        raise ValueError("Missing detection scores")
    output.mkdir(parents=True, exist_ok=False)
    binary = Image.fromarray(pixels.astype("uint8"))
    alpha = binary.point(lambda v: v * 255)
    masked = Image.composite(image, Image.new("RGB", image.size), alpha)
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    for box in boxes:
        draw.rectangle(box, outline="orange", width=3)
    tint = Image.blend(image, Image.new("RGB", image.size, "turquoise"), 0.45)
    overlay = Image.composite(tint, image, alpha)
    crop = binary.getbbox()
    if crop:
        masked.crop(crop).save(output / "crop.png")
    for label, preview in (
        ("mask", binary),
        ("boxes", marked),
        ("masked", masked),
        ("overlay", overlay),
        ("mask_preview", alpha),
    ):
        preview.save(output / f"{label}.png")
    record = dict(
        boxes=boxes,
        scores=scores,
        size=image.size,
        area_ratio=float(pixels.mean()),
        crop=crop,
        status="candidate" if crop else "empty",
        source="pseudo",
        sha256=digest(output / "mask.png"),
        ground_truth=False,
    )
    atomic_write_json(output / "evidence.json", record)
    return record


def grounded_smoke(
    image_path: Path,
    output: Path,
    detector_path: Path,
    sam_path: Path,
    device="cpu",
    prompt="food. prepared food.",
    box_threshold=0.25,
    text_threshold=0.2,
) -> dict:
    """Run class-agnostic DINO and SAM on one verified official Train image."""
    path = image_path.resolve()
    root = path.parents[2]
    key = path.relative_to(root / "images").with_suffix("").as_posix()
    if path.suffix != ".jpg" or key not in (root / "meta/train.txt").read_text().splitlines():
        raise ValueError("Only official train IDs allowed")
    if key in (root / "meta/test.txt").read_text().splitlines():
        raise ValueError("Protected Test ID")
    image = canonical(path.read_bytes())
    started = time.perf_counter()
    detector = GroundedMasks(detector_path, sam_path, device)
    loaded = time.perf_counter()
    boxes, mask = detector.predict(image, prompt, box_threshold, text_threshold)
    finished = time.perf_counter()
    record = save_evidence(image, boxes, mask, detector.scores, output)
    record.update(
        image_id=key,
        file_sha256=digest(path),
        prompt=prompt,
        device=device,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        load_seconds=loaded - started,
        inference_seconds=finished - loaded,
        weights={
            folder.name: digest(folder / "model.safetensors")
            for folder in (Path(detector_path), Path(sam_path))
        },
    )
    atomic_write_json(output / "evidence.json", record)
    return record
