from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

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
from src.viz.heatmaps import center_crop_model_input


def _require_packages():
    try:
        import matplotlib.pyplot as plt
        from PIL import Image, ImageFilter
    except ImportError as exc:
        raise ImportError("matplotlib and Pillow are required for glow figures.") from exc
    return plt, Image, ImageFilter


def _concept_candidates(attribute_names: tuple[str, ...], prefixes: tuple[str, ...]) -> list[int]:
    return [
        index
        for index, name in enumerate(attribute_names)
        if any(name.startswith(prefix) for prefix in prefixes)
    ]


def _part_mask(part_points, grid_size: int, image_size: int, sigma: float) -> np.ndarray:
    cell = image_size / grid_size
    coords = (np.arange(grid_size, dtype=float) + 0.5) * cell
    xs, ys = np.meshgrid(coords, coords)
    mask = np.zeros((grid_size, grid_size), dtype=float)
    sigma_sq = max(sigma, 1e-6) ** 2
    for point_x, point_y in part_points:
        dist_sq = (xs - point_x) ** 2 + (ys - point_y) ** 2
        mask = np.maximum(mask, np.exp(-0.5 * dist_sq / sigma_sq))
    return mask


def _normalize(values: np.ndarray) -> np.ndarray:
    max_value = float(values.max())
    min_value = float(values.min())
    if max_value <= min_value:
        return np.zeros_like(values)
    return (values - min_value) / (max_value - min_value)


def _group_heatmap(
    maps,
    scores,
    concept_indices: list[int],
    metadata,
    record,
    width: int,
    height: int,
    grid_size: int,
    image_size: int,
    crop_pct: float,
    gt_mask_sigma: float | None,
    top_k: int,
    part_only: bool,
) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]], list[str]]:
    if not concept_indices:
        return np.zeros((grid_size, grid_size), dtype=float), [], [], []

    ranked = sorted(
        concept_indices,
        key=lambda index: float(scores[index]),
        reverse=True,
    )[:top_k]
    combined = np.zeros((grid_size, grid_size), dtype=float)
    part_points_by_concept = []
    peak_points = []
    names = []

    for concept_idx in ranked:
        heatmap = maps[:, concept_idx].reshape(grid_size, grid_size).numpy().astype(float)
        part_ids = mapped_part_ids(metadata.attribute_names[concept_idx], metadata)
        part_points = visible_transformed_parts(
            record.parts,
            part_ids,
            width,
            height,
            image_size,
            crop_pct,
        )
        if gt_mask_sigma is not None and part_points:
            mask = _part_mask(part_points, grid_size, image_size, gt_mask_sigma)
            heatmap = mask if part_only else heatmap * mask
        combined = np.maximum(combined, heatmap)
        part_points_by_concept.extend(part_points)
        peak_points.append(peak_xy(maps[:, concept_idx], grid_size=grid_size, image_size=image_size))
        names.append(metadata.attribute_names[concept_idx])

    return _normalize(combined), part_points_by_concept, peak_points, names


def _upsampled_mask(
    heatmap: np.ndarray,
    image_size: int,
    quantile: float,
    blur_radius: float,
):
    _, Image, ImageFilter = _require_packages()
    threshold = float(np.quantile(heatmap, quantile)) if quantile > 0 else 0.0
    mask = np.where(heatmap >= threshold, heatmap, 0.0)
    mask = _normalize(mask)
    mask_img = Image.fromarray(np.uint8(mask * 255), mode="L").resize(
        (image_size, image_size),
        Image.Resampling.BICUBIC,
    )
    if blur_radius > 0:
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return np.asarray(mask_img, dtype=float) / 255.0


def _apply_glow(base: np.ndarray, mask: np.ndarray, color: tuple[float, float, float]) -> np.ndarray:
    alpha = 0.05 + 0.72 * mask[..., None]
    glow = np.ones_like(base) * np.array(color, dtype=float)
    screened = 1.0 - (1.0 - base) * (1.0 - glow * mask[..., None])
    return np.where(mask[..., None] > 0, base * (1.0 - alpha) + screened * alpha, base)


def render_eye_beak_glow(
    checkpoint: Path,
    feature_dir: Path,
    data_root: Path,
    output_dir: Path,
    max_images: int,
    skip_images: int,
    device: str,
    heatmap_mode: str,
    image_size: int,
    grid_size: int,
    crop_pct: float,
    gt_mask_sigma: float | None,
    quantile: float,
    blur_radius: float,
    distinct_classes: bool,
    show_markers: bool,
    part_only: bool,
) -> list[Path]:
    plt, Image, _ = _require_packages()
    resolved_device = resolve_device(device)
    model = load_cbm_checkpoint(checkpoint, resolved_device)
    metadata = load_concept_metadata(data_root, checkpoint, feature_dir)
    records = {record.image_id: record for record in metadata.records}
    output_dir.mkdir(parents=True, exist_ok=True)

    bill_indices = _concept_candidates(metadata.attribute_names, ("has_bill",))
    eye_indices = _concept_candidates(metadata.attribute_names, ("has_eye",))
    written = []
    seen_classes = set()
    seen_images = 0

    for batch in iter_feature_shards(feature_dir, resolved_device):
        output = model(batch["patch_features"])
        maps = localization_maps(output, heatmap_mode).detach().cpu()
        scores = output.concept_probs.detach().cpu()
        image_ids = batch["image_id"].detach().cpu().tolist()

        for batch_idx, image_id in enumerate(image_ids):
            record = records[int(image_id)]
            if distinct_classes and record.class_id in seen_classes:
                continue
            if seen_images < skip_images:
                seen_images += 1
                continue

            with Image.open(record.image_path) as image:
                width, height = image.size
                crop = center_crop_model_input(
                    image.convert("RGB"),
                    image_size=image_size,
                    crop_pct=crop_pct,
                )

            bill_map, bill_parts, bill_peaks, bill_names = _group_heatmap(
                maps[batch_idx],
                scores[batch_idx],
                bill_indices,
                metadata,
                record,
                width,
                height,
                grid_size,
                image_size,
                crop_pct,
                gt_mask_sigma,
                top_k=2,
                part_only=part_only,
            )
            eye_map, eye_parts, eye_peaks, eye_names = _group_heatmap(
                maps[batch_idx],
                scores[batch_idx],
                eye_indices,
                metadata,
                record,
                width,
                height,
                grid_size,
                image_size,
                crop_pct,
                gt_mask_sigma,
                top_k=1,
                part_only=part_only,
            )
            if bill_map.max() <= 0 and eye_map.max() <= 0:
                continue

            base = np.asarray(crop, dtype=float) / 255.0
            glow = base.copy()
            bill_mask = _upsampled_mask(bill_map, image_size, quantile, blur_radius)
            eye_mask = _upsampled_mask(eye_map, image_size, quantile, blur_radius)
            glow = _apply_glow(glow, bill_mask, (1.0, 0.74, 0.10))
            glow = _apply_glow(glow, eye_mask, (0.16, 0.90, 1.0))

            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(crop)
            axes[0].set_title(f"{record.class_name}\nimage {image_id}", fontsize=11)
            axes[0].axis("off")
            axes[1].imshow(np.clip(glow, 0.0, 1.0))
            axes[1].set_title("eye + beak glow", fontsize=11)
            axes[1].axis("off")
            if show_markers:
                if bill_parts:
                    axes[1].scatter(
                        [point[0] for point in bill_parts],
                        [point[1] for point in bill_parts],
                        s=22,
                        c="#ffd33d",
                        edgecolors="black",
                        linewidths=0.4,
                    )
                if eye_parts:
                    axes[1].scatter(
                        [point[0] for point in eye_parts],
                        [point[1] for point in eye_parts],
                        s=22,
                        c="#45e6ff",
                        edgecolors="black",
                        linewidths=0.4,
                    )
                for x, y in bill_peaks + eye_peaks:
                    axes[1].scatter([x], [y], s=34, marker="x", c="white", linewidths=1.6)

            fig.tight_layout()
            out_file = output_dir / f"image_{image_id}_eye_beak_glow.png"
            fig.savefig(out_file, dpi=180)
            plt.close(fig)
            written.append(out_file)
            seen_classes.add(record.class_id)
            if len(written) >= max_images:
                return written
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Render combined eye and beak glow figures.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("C:/Users/USER/Desktop/DATA/CUB_200_2011"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--skip-images", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--heatmap-mode",
        choices=("raw_prob", "attention", "attended_prob"),
        default="attended_prob",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--grid-size", type=int, default=14)
    parser.add_argument("--crop-pct", type=float, default=0.875)
    parser.add_argument("--gt-mask-sigma", type=float, default=None)
    parser.add_argument("--quantile", type=float, default=0.975)
    parser.add_argument("--blur-radius", type=float, default=4.0)
    parser.add_argument("--distinct-classes", action="store_true")
    parser.add_argument("--show-markers", action="store_true")
    parser.add_argument(
        "--part-only",
        action="store_true",
        help="Use CUB part annotations as the glow source instead of model heatmap evidence.",
    )
    args = parser.parse_args()
    files = render_eye_beak_glow(
        checkpoint=args.checkpoint,
        feature_dir=args.feature_dir,
        data_root=args.data_root,
        output_dir=args.output_dir,
        max_images=args.max_images,
        skip_images=args.skip_images,
        device=args.device,
        heatmap_mode=args.heatmap_mode,
        image_size=args.image_size,
        grid_size=args.grid_size,
        crop_pct=args.crop_pct,
        gt_mask_sigma=args.gt_mask_sigma,
        quantile=args.quantile,
        blur_radius=args.blur_radius,
        distinct_classes=args.distinct_classes,
        show_markers=args.show_markers,
        part_only=args.part_only,
    )
    for file in files:
        print(f"figure={file}")


if __name__ == "__main__":
    main()
