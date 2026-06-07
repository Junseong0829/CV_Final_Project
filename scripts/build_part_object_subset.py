from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

from src.data.cub import load_cub_metadata
from src.eval.localization import (
    load_cbm_checkpoint,
    localization_maps,
    mapped_part_ids,
    peak_xy,
    visible_transformed_parts,
)
from src.features.cache import iter_feature_shards, list_feature_shards
from src.train.sequential import resolve_device


def _require_packages():
    try:
        import torch
        from PIL import Image
    except ImportError as exc:
        raise ImportError("torch and Pillow are required to build a concept subset.") from exc
    return torch, Image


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
    return "other"


def concept_specificity(name: str) -> float:
    prefix = name.split("::", maxsplit=1)[0]
    broad = ("upperparts", "underparts", "head_pattern")
    if any(token in prefix for token in broad):
        return 0.75
    compact = ("bill", "eye", "crown", "forehead", "nape", "throat", "leg")
    if any(token in prefix for token in compact):
        return 1.12
    return 1.0


def score_concepts(
    checkpoint: Path,
    feature_dir: Path,
    data_root: Path,
    heatmap_mode: str,
    device: str,
    image_size: int = 224,
    grid_size: int = 14,
    crop_pct: float = 0.875,
    part_radius_fraction: float = 0.08,
) -> list[dict]:
    torch, Image = _require_packages()
    resolved_device = resolve_device(device)
    model = load_cbm_checkpoint(checkpoint, resolved_device)
    metadata = load_cub_metadata(data_root)
    records = {record.image_id: record for record in metadata.records}
    radius = image_size * math.sqrt(2.0) * part_radius_fraction
    hits = torch.zeros(len(metadata.attribute_names), dtype=torch.float64)
    totals = torch.zeros(len(metadata.attribute_names), dtype=torch.float64)
    active_counts = torch.zeros(len(metadata.attribute_names), dtype=torch.float64)
    size_cache: dict[int, tuple[int, int]] = {}

    with torch.no_grad():
        for batch in iter_feature_shards(feature_dir, resolved_device):
            output = model(batch["patch_features"])
            maps = localization_maps(output, heatmap_mode).detach().cpu()
            concepts = batch["concepts"].detach().cpu()
            image_ids = batch["image_id"].detach().cpu().tolist()

            for batch_idx, image_id in enumerate(image_ids):
                record = records[int(image_id)]
                if image_id not in size_cache:
                    with Image.open(record.image_path) as image:
                        size_cache[image_id] = image.size
                width, height = size_cache[image_id]
                active = concepts[batch_idx].nonzero(as_tuple=False).flatten()
                for concept_idx_tensor in active:
                    concept_idx = int(concept_idx_tensor.item())
                    active_counts[concept_idx] += 1
                    part_ids = mapped_part_ids(metadata.attribute_names[concept_idx], metadata)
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
                    totals[concept_idx] += 1
                    x, y = peak_xy(
                        maps[batch_idx, :, concept_idx],
                        grid_size=grid_size,
                        image_size=image_size,
                    )
                    if any(math.dist((x, y), point) <= radius for point in part_points):
                        hits[concept_idx] += 1

    max_total = float(totals.max().item())
    rows = []
    for idx, name in enumerate(metadata.attribute_names):
        total = float(totals[idx].item())
        hit_rate = float(hits[idx].item() / total) if total else 0.0
        support_bonus = math.log1p(total) / math.log1p(max_total) if max_total else 0.0
        specificity = concept_specificity(name)
        score = hit_rate * specificity + 0.04 * support_bonus
        rows.append(
            {
                "concept_index": idx,
                "attribute_index": metadata.attribute_indices[idx],
                "name": name,
                "group": concept_group(name),
                "part_total": total,
                "part_hits": float(hits[idx].item()),
                "part_hit_rate": hit_rate,
                "active_count": float(active_counts[idx].item()),
                "score": score,
            }
        )
    return rows


def select_balanced_subset(rows: list[dict], target_count: int) -> list[dict]:
    candidates = [
        row
        for row in rows
        if row["part_total"] > 0 and row["group"] != "other"
    ]
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in candidates:
        by_group[row["group"]].append(row)
    for group_rows in by_group.values():
        group_rows.sort(key=lambda row: (row["score"], row["part_total"]), reverse=True)

    selected: list[dict] = []
    selected_ids: set[int] = set()
    for group in sorted(by_group):
        for row in by_group[group][: min(3, len(by_group[group]))]:
            selected.append(row)
            selected_ids.add(row["concept_index"])

    group_caps = {
        group: max(3, math.ceil(target_count * len(group_rows) / len(candidates) * 1.35))
        for group, group_rows in by_group.items()
    }
    group_counts = defaultdict(int)
    for row in selected:
        group_counts[row["group"]] += 1

    for row in sorted(candidates, key=lambda item: (item["score"], item["part_total"]), reverse=True):
        if len(selected) >= target_count:
            break
        if row["concept_index"] in selected_ids:
            continue
        if group_counts[row["group"]] >= group_caps[row["group"]]:
            continue
        selected.append(row)
        selected_ids.add(row["concept_index"])
        group_counts[row["group"]] += 1

    if len(selected) < target_count:
        for row in sorted(candidates, key=lambda item: (item["score"], item["part_total"]), reverse=True):
            if len(selected) >= target_count:
                break
            if row["concept_index"] not in selected_ids:
                selected.append(row)
                selected_ids.add(row["concept_index"])

    return sorted(selected, key=lambda row: row["concept_index"])


def write_subset_cache(
    source_dir: Path,
    output_dir: Path,
    concept_indices: list[int],
    subset_metadata: dict,
) -> None:
    torch, _ = _require_packages()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index_file = source_dir / "index.json"
    if index_file.is_file():
        shutil.copy2(index_file, output_dir / "index.json")
    manifest_file = source_dir / "manifest.pt"
    if manifest_file.is_file():
        shutil.copy2(manifest_file, output_dir / "manifest.pt")

    concept_index_tensor = torch.tensor(concept_indices, dtype=torch.long)
    for shard in list_feature_shards(source_dir):
        payload = torch.load(shard, map_location="cpu")
        payload["concepts"] = payload["concepts"].index_select(1, concept_index_tensor)
        payload["concept_indices"] = concept_indices
        payload["attribute_indices"] = subset_metadata["attribute_indices"]
        torch.save(payload, output_dir / shard.name)
    (output_dir / "concept_subset.json").write_text(
        json.dumps(subset_metadata, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a part-object focused CUB concept subset.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-feature-dir", type=Path, required=True)
    parser.add_argument("--test-feature-dir", type=Path, required=True)
    parser.add_argument("--output-train-dir", type=Path, required=True)
    parser.add_argument("--output-test-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("C:/Users/USER/Desktop/DATA/CUB_200_2011"))
    parser.add_argument("--target-count", type=int, default=64)
    parser.add_argument(
        "--heatmap-mode",
        choices=("raw_prob", "attention", "attended_prob"),
        default="attended_prob",
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    metadata = load_cub_metadata(args.data_root)
    rows = score_concepts(
        checkpoint=args.checkpoint,
        feature_dir=args.train_feature_dir,
        data_root=args.data_root,
        heatmap_mode=args.heatmap_mode,
        device=args.device,
    )
    selected = select_balanced_subset(rows, args.target_count)
    concept_indices = [int(row["concept_index"]) for row in selected]
    subset_metadata = {
        "name": f"part_object_top{len(selected)}_{args.heatmap_mode}",
        "concept_indices": concept_indices,
        "attribute_indices": [int(metadata.attribute_indices[idx]) for idx in concept_indices],
        "attribute_names": [metadata.attribute_names[idx] for idx in concept_indices],
        "selection": {
            "source_checkpoint": str(args.checkpoint),
            "source_train_feature_dir": str(args.train_feature_dir),
            "target_count": args.target_count,
            "heatmap_mode": args.heatmap_mode,
            "group_counts": {
                group: sum(1 for row in selected if row["group"] == group)
                for group in sorted({row["group"] for row in selected})
            },
        },
        "scores": selected,
    }
    write_subset_cache(args.train_feature_dir, args.output_train_dir, concept_indices, subset_metadata)
    write_subset_cache(args.test_feature_dir, args.output_test_dir, concept_indices, subset_metadata)
    print(f"subset_name={subset_metadata['name']}")
    print(f"num_concepts={len(concept_indices)}")
    print(f"train_feature_dir={args.output_train_dir}")
    print(f"test_feature_dir={args.output_test_dir}")
    print("group_counts=" + json.dumps(subset_metadata["selection"]["group_counts"], sort_keys=True))


if __name__ == "__main__":
    main()
