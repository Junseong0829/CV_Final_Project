from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from src.data.cub import BoundingBox, CubMetadata, PartLocation, load_cub_metadata
from src.eval.metrics import load_cbm_checkpoint
from src.features.cache import iter_feature_shards
from src.train.sequential import resolve_device


ATTRIBUTE_PART_HINTS = (
    ("has_bill", ("beak",)),
    ("has_under_tail", ("tail",)),
    ("has_upper_tail", ("tail",)),
    ("has_tail", ("tail",)),
    ("has_wing", ("left wing", "right wing")),
    ("has_upperparts", ("back",)),
    ("has_underparts", ("belly", "breast")),
    ("has_breast", ("breast",)),
    ("has_belly", ("belly",)),
    ("has_back", ("back",)),
    ("has_crown", ("crown",)),
    ("has_forehead", ("forehead",)),
    ("has_nape", ("nape",)),
    ("has_throat", ("throat",)),
    ("has_eye", ("left eye", "right eye")),
    ("has_leg", ("left leg", "right leg")),
    ("has_head", ("crown", "forehead", "nape", "throat")),
)


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch is required for localization evaluation.") from exc
    return torch


def _require_pil():
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Pillow is required for image-size aware localization.") from exc
    return Image


def load_checkpoint_attribute_indices(checkpoint: str | Path) -> tuple[int, ...] | None:
    torch = _require_torch()
    payload = torch.load(checkpoint, map_location="cpu")
    indices = payload.get("attribute_indices")
    if indices is None:
        return None
    return tuple(int(index) for index in indices)


def load_feature_attribute_indices(feature_dir: str | Path) -> tuple[int, ...] | None:
    metadata_file = Path(feature_dir) / "concept_subset.json"
    if not metadata_file.is_file():
        return None
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    return tuple(int(index) for index in metadata["attribute_indices"])


def load_concept_metadata(
    data_root: str | Path,
    checkpoint: str | Path,
    feature_dir: str | Path,
) -> CubMetadata:
    attribute_indices = load_checkpoint_attribute_indices(checkpoint)
    if attribute_indices is None:
        attribute_indices = load_feature_attribute_indices(feature_dir)
    if attribute_indices is None:
        return load_cub_metadata(data_root)
    return load_cub_metadata(data_root, attribute_indices=attribute_indices)


def localization_maps(output, mode: str):
    if mode == "raw_prob":
        return output.patch_concept_probs
    if mode == "attention":
        return output.pool_weights
    if mode == "attended_prob":
        return output.patch_concept_probs * output.pool_weights
    raise ValueError("heatmap mode must be one of: raw_prob, attention, attended_prob")


def resize_center_crop_params(
    width: int,
    height: int,
    image_size: int = 224,
    crop_pct: float = 0.875,
) -> tuple[float, float, float]:
    resize_shorter = image_size / crop_pct
    scale = resize_shorter / min(width, height)
    resized_w = width * scale
    resized_h = height * scale
    crop_left = (resized_w - image_size) / 2.0
    crop_top = (resized_h - image_size) / 2.0
    return scale, crop_left, crop_top


def transform_point(
    x: float,
    y: float,
    width: int,
    height: int,
    image_size: int = 224,
    crop_pct: float = 0.875,
) -> tuple[float, float]:
    scale, crop_left, crop_top = resize_center_crop_params(
        width, height, image_size, crop_pct
    )
    return x * scale - crop_left, y * scale - crop_top


def transform_bbox(
    bbox: BoundingBox,
    width: int,
    height: int,
    image_size: int = 224,
    crop_pct: float = 0.875,
) -> BoundingBox:
    x1, y1 = transform_point(bbox.x, bbox.y, width, height, image_size, crop_pct)
    x2, y2 = transform_point(
        bbox.x + bbox.width,
        bbox.y + bbox.height,
        width,
        height,
        image_size,
        crop_pct,
    )
    x1 = max(0.0, min(float(image_size), x1))
    y1 = max(0.0, min(float(image_size), y1))
    x2 = max(0.0, min(float(image_size), x2))
    y2 = max(0.0, min(float(image_size), y2))
    return BoundingBox(x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))


def peak_xy(heatmap, grid_size: int = 14, image_size: int = 224) -> tuple[float, float]:
    peak = int(heatmap.argmax().item())
    row = peak // grid_size
    col = peak % grid_size
    cell = image_size / grid_size
    return (col + 0.5) * cell, (row + 0.5) * cell


def point_in_bbox(x: float, y: float, bbox: BoundingBox) -> bool:
    return bbox.x <= x <= bbox.x + bbox.width and bbox.y <= y <= bbox.y + bbox.height


def mapped_part_ids(attribute_name: str, metadata: CubMetadata) -> tuple[int, ...]:
    part_name_to_id = {name.lower(): part_id for part_id, name in metadata.part_names.items()}
    prefix = attribute_name.split("::", maxsplit=1)[0]
    names = ()
    for hint, part_names in ATTRIBUTE_PART_HINTS:
        if prefix.startswith(hint):
            names = part_names
            break
    return tuple(part_name_to_id[name] for name in names if name in part_name_to_id)


def visible_transformed_parts(
    parts: dict[int, PartLocation],
    part_ids: tuple[int, ...],
    width: int,
    height: int,
    image_size: int,
    crop_pct: float,
) -> list[tuple[float, float]]:
    points = []
    for part_id in part_ids:
        location = parts.get(part_id)
        if location is None or not location.visible:
            continue
        x, y = transform_point(
            location.x, location.y, width, height, image_size, crop_pct
        )
        if 0 <= x <= image_size and 0 <= y <= image_size:
            points.append((x, y))
    return points


def evaluate_localization(
    checkpoint: str | Path,
    feature_dir: str | Path,
    data_root: str | Path,
    device: str = "auto",
    image_size: int = 224,
    grid_size: int = 14,
    crop_pct: float = 0.875,
    part_radius_fraction: float = 0.08,
    heatmap_mode: str = "raw_prob",
) -> dict[str, float]:
    torch = _require_torch()
    Image = _require_pil()
    resolved_device = resolve_device(device)
    model = load_cbm_checkpoint(checkpoint, resolved_device)
    metadata = load_concept_metadata(data_root, checkpoint, feature_dir)
    records = {record.image_id: record for record in metadata.records}
    size_cache: dict[int, tuple[int, int]] = {}

    bbox_hits = 0
    bbox_total = 0
    part_hits = 0
    part_total = 0
    radius = image_size * math.sqrt(2.0) * part_radius_fraction

    with torch.no_grad():
        for batch in iter_feature_shards(feature_dir, resolved_device):
            output = model(batch["patch_features"])
            heatmaps = localization_maps(output, heatmap_mode).detach().cpu()
            concepts = batch["concepts"].detach().cpu()
            image_ids = batch["image_id"].detach().cpu().tolist()

            for batch_idx, image_id in enumerate(image_ids):
                record = records[int(image_id)]
                if image_id not in size_cache:
                    with Image.open(record.image_path) as image:
                        size_cache[image_id] = image.size
                width, height = size_cache[image_id]
                transformed_bbox = transform_bbox(
                    record.bbox, width, height, image_size, crop_pct
                )
                active_concepts = concepts[batch_idx].nonzero(as_tuple=False).flatten()
                for concept_idx_tensor in active_concepts:
                    concept_idx = int(concept_idx_tensor.item())
                    x, y = peak_xy(
                        heatmaps[batch_idx, :, concept_idx],
                        grid_size=grid_size,
                        image_size=image_size,
                    )
                    bbox_total += 1
                    if point_in_bbox(x, y, transformed_bbox):
                        bbox_hits += 1

                    part_ids = mapped_part_ids(
                        metadata.attribute_names[concept_idx], metadata
                    )
                    if not part_ids:
                        continue
                    part_points = visible_transformed_parts(
                        record.parts,
                        part_ids,
                        width,
                        height,
                        image_size,
                        crop_pct,
                    )
                    if not part_points:
                        continue
                    part_total += 1
                    if any(math.dist((x, y), point) <= radius for point in part_points):
                        part_hits += 1

    return {
        "bbox_foreground_accuracy": bbox_hits / max(bbox_total, 1),
        "part_pointing_game_accuracy": part_hits / max(part_total, 1),
        "bbox_evaluated_concepts": float(bbox_total),
        "part_evaluated_concepts": float(part_total),
        "heatmap_mode": heatmap_mode,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CBM localization metrics")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("C:/Users/USER/Desktop/DATA/CUB_200_2011"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--grid-size", type=int, default=14)
    parser.add_argument("--crop-pct", type=float, default=0.875)
    parser.add_argument("--part-radius-fraction", type=float, default=0.08)
    parser.add_argument(
        "--heatmap-mode",
        choices=("raw_prob", "attention", "attended_prob"),
        default="raw_prob",
    )
    args = parser.parse_args()
    metrics = evaluate_localization(
        checkpoint=args.checkpoint,
        feature_dir=args.feature_dir,
        data_root=args.data_root,
        device=args.device,
        image_size=args.image_size,
        grid_size=args.grid_size,
        crop_pct=args.crop_pct,
        part_radius_fraction=args.part_radius_fraction,
        heatmap_mode=args.heatmap_mode,
    )
    for key, value in metrics.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
