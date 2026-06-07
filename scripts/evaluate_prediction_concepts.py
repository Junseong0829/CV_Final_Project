from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from src.eval.localization import (
    load_concept_metadata,
    localization_maps,
    mapped_part_ids,
    peak_xy,
    visible_transformed_parts,
)
from src.eval.metrics import load_cbm_checkpoint
from src.features.cache import iter_feature_shards
from src.train.sequential import resolve_device


def _require_pil():
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Pillow is required for image-size aware validation.") from exc
    return Image


def concept_group(name: str) -> str:
    prefix = name.split("::", maxsplit=1)[0]
    if "bill" in prefix:
        return "beak"
    if "wing" in prefix:
        return "wing"
    if "tail" in prefix:
        return "tail"
    if any(token in prefix for token in ("crown", "forehead", "nape", "throat", "eye", "head")):
        return "head"
    if any(token in prefix for token in ("breast", "belly", "back", "upperparts", "underparts")):
        return "torso"
    if "leg" in prefix:
        return "leg"
    return "unmapped"


def top_contributing_concepts(model, pred_class: int, concept_probs, top_k: int, positive_only: bool):
    weights = model.classifier.weight.detach().cpu()[pred_class]
    probs = concept_probs.detach().cpu()
    contributions = weights * probs
    rows = []
    for concept_idx_tensor in contributions.argsort(descending=True):
        concept_idx = int(concept_idx_tensor.item())
        contribution = float(contributions[concept_idx].item())
        if positive_only and contribution <= 0:
            continue
        rows.append(
            {
                "concept_idx": concept_idx,
                "contribution": contribution,
                "probability": float(probs[concept_idx].item()),
                "weight": float(weights[concept_idx].item()),
            }
        )
        if len(rows) >= top_k:
            break
    return rows


def evaluate_prediction_concepts(
    checkpoint: Path,
    feature_dir: Path,
    data_root: Path,
    top_k: int,
    device: str,
    heatmap_mode: str,
    image_size: int,
    grid_size: int,
    crop_pct: float,
    part_radius_fraction: float,
    positive_only: bool,
    max_images: int | None,
) -> dict:
    Image = _require_pil()
    resolved_device = resolve_device(device)
    model = load_cbm_checkpoint(checkpoint, resolved_device)
    metadata = load_concept_metadata(data_root, checkpoint, feature_dir)
    records = {record.image_id: record for record in metadata.records}
    radius = image_size * math.sqrt(2.0) * part_radius_fraction
    size_cache: dict[int, tuple[int, int]] = {}

    total_images = 0
    correct_images = 0
    top_reason_total = 0
    mapped_total = 0
    visible_total = 0
    hit_total = 0
    weighted_visible = 0.0
    weighted_hit = 0.0
    rank_counts = defaultdict(lambda: Counter(total=0, mapped=0, visible=0, hit=0))
    group_counts = defaultdict(lambda: Counter(total=0, mapped=0, visible=0, hit=0))
    unmapped_names = Counter()
    miss_names = Counter()
    hit_names = Counter()

    for batch in iter_feature_shards(feature_dir, resolved_device):
        output = model(batch["patch_features"])
        maps = localization_maps(output, heatmap_mode).detach().cpu()
        concept_probs = output.concept_probs.detach().cpu()
        labels = batch["class_id"].detach().cpu().tolist()
        pred_classes = output.class_logits.argmax(dim=1).detach().cpu().tolist()
        image_ids = batch["image_id"].detach().cpu().tolist()

        for batch_idx, image_id in enumerate(image_ids):
            if max_images is not None and total_images >= max_images:
                break
            total_images += 1
            pred_class = int(pred_classes[batch_idx])
            if pred_class == int(labels[batch_idx]):
                correct_images += 1

            record = records[int(image_id)]
            if image_id not in size_cache:
                with Image.open(record.image_path) as image:
                    size_cache[image_id] = image.size
            width, height = size_cache[image_id]

            reasons = top_contributing_concepts(
                model,
                pred_class,
                concept_probs[batch_idx],
                top_k=top_k,
                positive_only=positive_only,
            )
            for rank, reason in enumerate(reasons, start=1):
                concept_idx = int(reason["concept_idx"])
                concept_name = metadata.attribute_names[concept_idx]
                group = concept_group(concept_name)
                rank_counts[rank]["total"] += 1
                group_counts[group]["total"] += 1
                top_reason_total += 1

                part_ids = mapped_part_ids(concept_name, metadata)
                if not part_ids:
                    unmapped_names[concept_name] += 1
                    continue
                rank_counts[rank]["mapped"] += 1
                group_counts[group]["mapped"] += 1
                mapped_total += 1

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
                rank_counts[rank]["visible"] += 1
                group_counts[group]["visible"] += 1
                visible_total += 1
                weighted_visible += max(0.0, float(reason["contribution"]))

                peak = peak_xy(
                    maps[batch_idx, :, concept_idx],
                    grid_size=grid_size,
                    image_size=image_size,
                )
                hit = any(math.dist(peak, point) <= radius for point in part_points)
                if hit:
                    rank_counts[rank]["hit"] += 1
                    group_counts[group]["hit"] += 1
                    hit_total += 1
                    weighted_hit += max(0.0, float(reason["contribution"]))
                    hit_names[concept_name] += 1
                else:
                    miss_names[concept_name] += 1
        if max_images is not None and total_images >= max_images:
            break

    def rate(num: float, den: float) -> float:
        return float(num / den) if den else 0.0

    return {
        "checkpoint": str(checkpoint),
        "feature_dir": str(feature_dir),
        "top_k": top_k,
        "heatmap_mode": heatmap_mode,
        "num_images": total_images,
        "top1_accuracy": rate(correct_images, total_images),
        "top_reason_total": top_reason_total,
        "mapped_reason_rate": rate(mapped_total, top_reason_total),
        "visible_part_rate": rate(visible_total, top_reason_total),
        "part_hit_rate": rate(hit_total, visible_total),
        "weighted_part_hit_rate": rate(weighted_hit, weighted_visible),
        "rank_hit_rates": {
            str(rank): {
                "total": counts["total"],
                "mapped_rate": rate(counts["mapped"], counts["total"]),
                "visible_rate": rate(counts["visible"], counts["total"]),
                "hit_rate": rate(counts["hit"], counts["visible"]),
            }
            for rank, counts in sorted(rank_counts.items())
        },
        "group_hit_rates": {
            group: {
                "total": counts["total"],
                "mapped": counts["mapped"],
                "visible": counts["visible"],
                "hit": counts["hit"],
                "hit_rate": rate(counts["hit"], counts["visible"]),
            }
            for group, counts in sorted(group_counts.items())
        },
        "most_common_misses": miss_names.most_common(12),
        "most_common_hits": hit_names.most_common(12),
        "most_common_unmapped": unmapped_names.most_common(12),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate whether top prediction concepts localize to their known CUB parts.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("C:/Users/USER/Desktop/DATA/CUB_200_2011"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--heatmap-mode",
        choices=("raw_prob", "attention", "attended_prob"),
        default="attended_prob",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--grid-size", type=int, default=14)
    parser.add_argument("--crop-pct", type=float, default=0.875)
    parser.add_argument("--part-radius-fraction", type=float, default=0.08)
    parser.add_argument("--include-negative", action="store_true")
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()
    result = evaluate_prediction_concepts(
        checkpoint=args.checkpoint,
        feature_dir=args.feature_dir,
        data_root=args.data_root,
        top_k=args.top_k,
        device=args.device,
        heatmap_mode=args.heatmap_mode,
        image_size=args.image_size,
        grid_size=args.grid_size,
        crop_pct=args.crop_pct,
        part_radius_fraction=args.part_radius_fraction,
        positive_only=not args.include_negative,
        max_images=args.max_images,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
