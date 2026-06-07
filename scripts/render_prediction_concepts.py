from __future__ import annotations

import argparse
import math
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
from src.viz.heatmaps import (
    _prepare_heatmap,
    _to_glow_rgba,
    center_crop_model_input,
)


def _require_packages():
    try:
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError as exc:
        raise ImportError("matplotlib and Pillow are required for explanation figures.") from exc
    return plt, Image


def _concept_hit_status(
    concept_map,
    concept_name: str,
    metadata,
    record,
    width: int,
    height: int,
    image_size: int,
    grid_size: int,
    crop_pct: float,
    radius_fraction: float,
) -> tuple[list[tuple[float, float]], tuple[float, float], bool | None]:
    part_ids = mapped_part_ids(concept_name, metadata)
    part_points = visible_transformed_parts(
        record.parts,
        part_ids,
        width,
        height,
        image_size,
        crop_pct,
    )
    peak = peak_xy(concept_map, grid_size=grid_size, image_size=image_size)
    if not part_ids or not part_points:
        return part_points, peak, None
    radius = image_size * math.sqrt(2.0) * radius_fraction
    hit = any(math.dist(peak, point) <= radius for point in part_points)
    return part_points, peak, hit


def _top_contributing_concepts(model, pred_class: int, concept_probs, top_k: int, positive_only: bool) -> list[tuple[int, float, float, float]]:
    weights = model.classifier.weight.detach().cpu()[pred_class]
    probs = concept_probs.detach().cpu()
    contributions = weights * probs
    order = contributions.argsort(descending=True)
    rows = []
    for concept_idx_tensor in order:
        concept_idx = int(concept_idx_tensor.item())
        contribution = float(contributions[concept_idx].item())
        if positive_only and contribution <= 0:
            continue
        rows.append(
            (
                concept_idx,
                contribution,
                float(probs[concept_idx].item()),
                float(weights[concept_idx].item()),
            )
        )
        if len(rows) >= top_k:
            break
    return rows


def render_prediction_concepts(
    checkpoint: Path,
    feature_dir: Path,
    data_root: Path,
    output_dir: Path,
    max_images: int,
    skip_images: int,
    top_k: int,
    device: str,
    heatmap_mode: str,
    image_size: int,
    grid_size: int,
    crop_pct: float,
    heatmap_quantile: float,
    part_mask_sigma: float | None,
    part_radius_fraction: float,
    positive_only: bool,
    class_name_contains: str | None,
    distinct_predictions: bool,
) -> list[Path]:
    plt, Image = _require_packages()
    resolved_device = resolve_device(device)
    model = load_cbm_checkpoint(checkpoint, resolved_device)
    metadata = load_concept_metadata(data_root, checkpoint, feature_dir)
    records = {record.image_id: record for record in metadata.records}
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    seen_predictions = set()
    seen_images = 0

    for batch in iter_feature_shards(feature_dir, resolved_device):
        output = model(batch["patch_features"])
        maps = localization_maps(output, heatmap_mode).detach().cpu()
        concept_probs = output.concept_probs.detach().cpu()
        pred_classes = output.class_logits.argmax(dim=1).detach().cpu().tolist()
        image_ids = batch["image_id"].detach().cpu().tolist()

        for batch_idx, image_id in enumerate(image_ids):
            record = records[int(image_id)]
            pred_class = int(pred_classes[batch_idx])
            pred_name = metadata.class_names[pred_class]
            if class_name_contains and class_name_contains.lower() not in pred_name.lower() and class_name_contains.lower() not in record.class_name.lower():
                continue
            if distinct_predictions and pred_class in seen_predictions:
                continue
            if seen_images < skip_images:
                seen_images += 1
                continue

            reason_rows = _top_contributing_concepts(
                model,
                pred_class,
                concept_probs[batch_idx],
                top_k=top_k,
                positive_only=positive_only,
            )
            if not reason_rows:
                continue

            with Image.open(record.image_path) as image:
                width, height = image.size
                crop = center_crop_model_input(
                    image.convert("RGB"),
                    image_size=image_size,
                    crop_pct=crop_pct,
                )

            cols = 1 + len(reason_rows)
            fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4))
            if cols == 1:
                axes = [axes]
            axes[0].imshow(crop)
            axes[0].set_title(
                f"pred: {pred_name}\ntrue: {record.class_name}\nimage {image_id}",
                fontsize=9,
            )
            axes[0].axis("off")

            for axis, (concept_idx, contribution, prob, weight) in zip(axes[1:], reason_rows):
                concept_name = metadata.attribute_names[concept_idx]
                concept_map = maps[batch_idx, :, concept_idx]
                part_points, peak, hit = _concept_hit_status(
                    concept_map,
                    concept_name,
                    metadata,
                    record,
                    width,
                    height,
                    image_size,
                    grid_size,
                    crop_pct,
                    part_radius_fraction,
                )
                heatmap = _prepare_heatmap(
                    concept_map,
                    quantile=heatmap_quantile,
                    part_points=part_points,
                    grid_size=grid_size,
                    image_size=image_size,
                    part_mask_sigma=part_mask_sigma,
                )
                axis.imshow(crop)
                axis.imshow(
                    _to_glow_rgba(heatmap),
                    extent=(0, image_size, image_size, 0),
                    interpolation="nearest",
                )
                if part_points:
                    axis.scatter(
                        [point[0] for point in part_points],
                        [point[1] for point in part_points],
                        s=30,
                        c="#65d66e",
                        edgecolors="black",
                        linewidths=0.5,
                    )
                axis.scatter(
                    [peak[0]],
                    [peak[1]],
                    s=44,
                    marker="x",
                    c="#52c7ff",
                    linewidths=1.8,
                )
                status = "unmapped" if hit is None else ("hit" if hit else "miss")
                axis.set_title(
                    f"{concept_name}\ncontrib={contribution:.3f} p={prob:.2f} w={weight:.2f} {status}",
                    fontsize=8,
                )
                axis.axis("off")

            fig.tight_layout()
            out_file = output_dir / f"image_{image_id}_prediction_concepts.png"
            fig.savefig(out_file, dpi=170)
            plt.close(fig)
            written.append(out_file)
            seen_predictions.add(pred_class)
            if len(written) >= max_images:
                return written
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Render top contributing concept heatmaps for model predictions.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("C:/Users/USER/Desktop/DATA/CUB_200_2011"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--skip-images", type=int, default=0)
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
    parser.add_argument("--heatmap-quantile", type=float, default=0.92)
    parser.add_argument("--part-mask-sigma", type=float, default=None)
    parser.add_argument("--part-radius-fraction", type=float, default=0.08)
    parser.add_argument("--include-negative", action="store_true")
    parser.add_argument("--class-name-contains", default=None)
    parser.add_argument("--distinct-predictions", action="store_true")
    args = parser.parse_args()
    files = render_prediction_concepts(
        checkpoint=args.checkpoint,
        feature_dir=args.feature_dir,
        data_root=args.data_root,
        output_dir=args.output_dir,
        max_images=args.max_images,
        skip_images=args.skip_images,
        top_k=args.top_k,
        device=args.device,
        heatmap_mode=args.heatmap_mode,
        image_size=args.image_size,
        grid_size=args.grid_size,
        crop_pct=args.crop_pct,
        heatmap_quantile=args.heatmap_quantile,
        part_mask_sigma=args.part_mask_sigma,
        part_radius_fraction=args.part_radius_fraction,
        positive_only=not args.include_negative,
        class_name_contains=args.class_name_contains,
        distinct_predictions=args.distinct_predictions,
    )
    for file in files:
        print(f"figure={file}")


if __name__ == "__main__":
    main()
