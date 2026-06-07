from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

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


def _require_packages():
    try:
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError as exc:
        raise ImportError("matplotlib and Pillow are required for heatmap figures.") from exc
    return plt, Image


def center_crop_model_input(
    image,
    image_size: int = 224,
    crop_pct: float = 0.875,
):
    resize_shorter = image_size / crop_pct
    width, height = image.size
    scale = resize_shorter / min(width, height)
    resized = image.resize((round(width * scale), round(height * scale)))
    resized_w, resized_h = resized.size
    left = round((resized_w - image_size) / 2)
    top = round((resized_h - image_size) / 2)
    return resized.crop((left, top, left + image_size, top + image_size))


def _filter_concept_indices(
    concept_indices: Iterable,
    attribute_names: tuple[str, ...],
    prefixes: tuple[str, ...],
) -> list[int]:
    indices = [int(index.item()) for index in concept_indices]
    if not prefixes:
        return indices
    return [
        index
        for index in indices
        if any(attribute_names[index].startswith(prefix) for prefix in prefixes)
    ]


def _part_gaussian_mask(part_points, grid_size: int, image_size: int, sigma: float):
    import numpy as np

    cell = image_size / grid_size
    coords = (np.arange(grid_size, dtype=float) + 0.5) * cell
    xs, ys = np.meshgrid(coords, coords)
    mask = np.zeros((grid_size, grid_size), dtype=float)
    sigma_sq = max(sigma, 1e-6) ** 2
    for point_x, point_y in part_points:
        dist_sq = (xs - point_x) ** 2 + (ys - point_y) ** 2
        mask = np.maximum(mask, np.exp(-0.5 * dist_sq / sigma_sq))
    return mask


def _prepare_heatmap(
    heatmap,
    quantile: float,
    part_points,
    grid_size: int,
    image_size: int,
    part_mask_sigma: float | None,
):
    import numpy as np

    array = heatmap.reshape(grid_size, grid_size).numpy().astype(float)
    if part_mask_sigma is not None and part_points:
        array = array * _part_gaussian_mask(
            part_points,
            grid_size=grid_size,
            image_size=image_size,
            sigma=part_mask_sigma,
        )
    max_value = float(array.max())
    min_value = float(array.min())
    if max_value > min_value:
        array = (array - min_value) / (max_value - min_value)
    if quantile > 0:
        threshold = float(np.quantile(array, quantile))
        array = np.ma.masked_where(array < threshold, array)
    return array


def _to_glow_rgba(heatmap):
    import numpy as np

    masked = np.ma.asarray(heatmap)
    mask = np.ma.getmaskarray(masked)
    values = np.ma.filled(masked, 0.0).astype(float)
    visible = ~mask
    if visible.any():
        visible_values = values[visible]
        visible_min = float(visible_values.min())
        visible_max = float(visible_values.max())
        if visible_max > visible_min:
            values[visible] = (visible_values - visible_min) / (visible_max - visible_min)
        else:
            values[visible] = 1.0

    rgba = np.zeros((*values.shape, 4), dtype=float)
    rgba[..., 0] = 1.0
    rgba[..., 1] = 0.45 + 0.55 * values
    rgba[..., 2] = 0.06 + 0.12 * (1.0 - values)
    rgba[..., 3] = np.where(visible, 0.22 + 0.58 * values, 0.0)
    return rgba


def render_heatmaps(
    checkpoint: str | Path,
    feature_dir: str | Path,
    data_root: str | Path,
    output_dir: str | Path,
    max_images: int = 4,
    concepts_per_image: int = 3,
    device: str = "auto",
    image_size: int = 224,
    grid_size: int = 14,
    crop_pct: float = 0.875,
    heatmap_mode: str = "raw_prob",
    overlay_parts: bool = False,
    concept_prefixes: tuple[str, ...] = (),
    heatmap_quantile: float = 0.0,
    part_mask_sigma: float | None = None,
) -> list[Path]:
    plt, Image = _require_packages()
    resolved_device = resolve_device(device)
    model = load_cbm_checkpoint(checkpoint, resolved_device)
    metadata = load_concept_metadata(data_root, checkpoint, feature_dir)
    records = {record.image_id: record for record in metadata.records}
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    written = []

    for batch in iter_feature_shards(feature_dir, resolved_device):
        output = model(batch["patch_features"])
        heatmaps = localization_maps(output, heatmap_mode).detach().cpu()
        concept_scores = output.concept_probs.detach().cpu()
        concepts = batch["concepts"].detach().cpu()
        image_ids = batch["image_id"].detach().cpu().tolist()

        for batch_idx, image_id in enumerate(image_ids):
            if len(written) >= max_images:
                return written
            record = records[int(image_id)]
            active = concepts[batch_idx].nonzero(as_tuple=False).flatten()
            active = _filter_concept_indices(
                active,
                metadata.attribute_names,
                concept_prefixes,
            )
            if len(active) == 0:
                candidate_indices = list(range(len(metadata.attribute_names)))
                if concept_prefixes:
                    candidate_indices = [
                        index
                        for index in candidate_indices
                        if any(
                            metadata.attribute_names[index].startswith(prefix)
                            for prefix in concept_prefixes
                        )
                    ]
                if not candidate_indices:
                    continue
                candidate_scores = concept_scores[batch_idx, candidate_indices]
                order = candidate_scores.argsort(descending=True)[:concepts_per_image]
                concept_indices = [candidate_indices[int(idx.item())] for idx in order]
            else:
                active_scores = concept_scores[batch_idx, active]
                order = active_scores.argsort(descending=True)[:concepts_per_image]
                concept_indices = [active[int(idx.item())] for idx in order]

            with Image.open(record.image_path) as image:
                width, height = image.size
                crop = center_crop_model_input(
                    image.convert("RGB"), image_size=image_size, crop_pct=crop_pct
                )

            cols = 1 + len(concept_indices)
            fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4))
            if cols == 1:
                axes = [axes]
            axes[0].imshow(crop)
            axes[0].set_title(f"{record.class_name}\nimage {image_id}")
            axes[0].axis("off")
            for axis, concept_idx in zip(axes[1:], concept_indices):
                axis.imshow(crop)
                part_ids = mapped_part_ids(metadata.attribute_names[concept_idx], metadata)
                part_points = visible_transformed_parts(
                    record.parts,
                    part_ids,
                    width,
                    height,
                    image_size,
                    crop_pct,
                )
                heatmap = _prepare_heatmap(
                    heatmaps[batch_idx, :, concept_idx],
                    quantile=heatmap_quantile,
                    part_points=part_points,
                    grid_size=grid_size,
                    image_size=image_size,
                    part_mask_sigma=part_mask_sigma,
                )
                axis.imshow(
                    _to_glow_rgba(heatmap),
                    extent=(0, image_size, image_size, 0),
                    interpolation="nearest",
                )
                if overlay_parts:
                    if part_points:
                        xs = [point[0] for point in part_points]
                        ys = [point[1] for point in part_points]
                        axis.scatter(xs, ys, s=32, c="#65d66e", edgecolors="black", linewidths=0.5)
                    peak_x, peak_y = peak_xy(
                        heatmaps[batch_idx, :, concept_idx],
                        grid_size=grid_size,
                        image_size=image_size,
                    )
                    axis.scatter(
                        [peak_x],
                        [peak_y],
                        s=48,
                        marker="x",
                        c="#52c7ff",
                        linewidths=1.8,
                    )
                axis.set_title(metadata.attribute_names[concept_idx], fontsize=8)
                axis.axis("off")
            fig.tight_layout()
            out_file = output_root / f"image_{image_id}_heatmaps.png"
            fig.savefig(out_file, dpi=160)
            plt.close(fig)
            written.append(out_file)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Render CBM concept heatmaps")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("C:/Users/USER/Desktop/DATA/CUB_200_2011"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures/heatmaps"))
    parser.add_argument("--max-images", type=int, default=4)
    parser.add_argument("--concepts-per-image", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--grid-size", type=int, default=14)
    parser.add_argument("--crop-pct", type=float, default=0.875)
    parser.add_argument(
        "--heatmap-mode",
        choices=("raw_prob", "attention", "attended_prob"),
        default="raw_prob",
    )
    parser.add_argument("--overlay-parts", action="store_true")
    parser.add_argument(
        "--concept-prefix",
        action="append",
        default=[],
        help="Only render concepts whose attribute name starts with this prefix. Can be repeated.",
    )
    parser.add_argument(
        "--heatmap-quantile",
        type=float,
        default=0.0,
        help="Hide heatmap values below this quantile after normalization, e.g. 0.9.",
    )
    parser.add_argument(
        "--part-mask-sigma",
        type=float,
        default=None,
        help="Optional GT-part Gaussian mask sigma in pixels. This constrains the visualization to annotated parts.",
    )
    args = parser.parse_args()
    files = render_heatmaps(
        checkpoint=args.checkpoint,
        feature_dir=args.feature_dir,
        data_root=args.data_root,
        output_dir=args.output_dir,
        max_images=args.max_images,
        concepts_per_image=args.concepts_per_image,
        device=args.device,
        image_size=args.image_size,
        grid_size=args.grid_size,
        crop_pct=args.crop_pct,
        heatmap_mode=args.heatmap_mode,
        overlay_parts=args.overlay_parts,
        concept_prefixes=tuple(args.concept_prefix),
        heatmap_quantile=args.heatmap_quantile,
        part_mask_sigma=args.part_mask_sigma,
    )
    for file in files:
        print(f"figure={file}")


if __name__ == "__main__":
    main()
