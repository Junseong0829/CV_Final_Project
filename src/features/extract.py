from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.cub import CubImageDataset, load_cub_metadata
from src.features.backbones import (
    DINO_PATTERNS,
    SUPERVISED_PATTERNS,
    FrozenPatchBackbone,
    build_data_transform,
    discover_and_verify,
    format_choice,
    sanitize_model_tag,
    verify_backbone_tag,
)


def _require_torch():
    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise ImportError(
            "torch is required for feature extraction. Install PyTorch first."
        ) from exc
    return torch, DataLoader


def _require_tqdm():
    try:
        from tqdm import tqdm
    except ImportError:
        return lambda iterable, **_: iterable
    return tqdm


def default_device():
    torch, _ = _require_torch()
    return "cuda" if torch.cuda.is_available() else "cpu"


def collate_feature_batch(samples: list[dict]) -> dict:
    torch, _ = _require_torch()
    return {
        "image": torch.stack([sample["image"] for sample in samples], dim=0),
        "image_id": torch.tensor([sample["image_id"] for sample in samples], dtype=torch.long),
        "class_id": torch.tensor([sample["class_id"] for sample in samples], dtype=torch.long),
        "concepts": torch.tensor([sample["concepts"] for sample in samples], dtype=torch.float32),
        "path": [str(sample["path"]) for sample in samples],
    }


def resolve_choice(role: str, selected_tag: str | None):
    if selected_tag:
        return verify_backbone_tag(role, selected_tag)
    patterns = SUPERVISED_PATTERNS if role == "supervised" else DINO_PATTERNS
    return discover_and_verify(role, patterns)


def cache_features(
    data_root: Path,
    role: str,
    output_root: Path,
    selected_tag: str | None = None,
    split: str = "all",
    batch_size: int = 32,
    num_workers: int = 0,
    device: str = "auto",
    overwrite: bool = False,
) -> Path:
    torch, DataLoader = _require_torch()
    tqdm = _require_tqdm()

    choice = resolve_choice(role, selected_tag)
    print(format_choice(choice))

    resolved_device = default_device() if device == "auto" else device
    transform = build_data_transform(choice.tag)
    metadata = load_cub_metadata(data_root)
    dataset = CubImageDataset(metadata, split=split, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(resolved_device == "cuda"),
        collate_fn=collate_feature_batch,
    )

    model = FrozenPatchBackbone(choice.tag, pretrained=True).to(resolved_device)
    backbone_dir = f"{role}_{sanitize_model_tag(choice.tag)}"
    out_dir = output_root / backbone_dir / split
    out_dir.mkdir(parents=True, exist_ok=True)

    index_entries = []
    for batch_idx, batch in enumerate(tqdm(loader, desc=f"cache {role}:{split}")):
        out_file = out_dir / f"batch_{batch_idx:05d}.pt"
        if out_file.exists() and not overwrite:
            index_entries.append(
                {
                    "file": out_file.name,
                    "count": int(batch["image_id"].shape[0]),
                }
            )
            continue
        images = batch["image"].to(resolved_device, non_blocking=True)
        patch_features = model(images).detach().cpu().to(torch.float32)
        payload = {
            "patch_features": patch_features,
            "image_id": batch["image_id"],
            "class_id": batch["class_id"],
            "concepts": batch["concepts"],
            "path": batch["path"],
            "backbone": choice.tag,
            "grid_size": choice.grid_size,
        }
        torch.save(payload, out_file)
        index_entries.append(
            {
                "file": out_file.name,
                "count": int(batch["image_id"].shape[0]),
            }
        )

    manifest = {
        "role": choice.role,
        "tag": choice.tag,
        "split": split,
        "num_records": len(dataset),
        "batch_size": batch_size,
        "grid_size": choice.grid_size,
        "feature_dim": choice.feature_dim,
    }
    torch.save(manifest, out_dir / "manifest.pt")
    (out_dir / "index.json").write_text(
        json.dumps({"batches": index_entries}, indent=2),
        encoding="utf-8",
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache frozen ViT patch features")
    parser.add_argument("--data-root", type=Path, default=Path("C:/Users/USER/Desktop/DATA/CUB_200_2011"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/features"))
    parser.add_argument("--role", choices=["supervised", "dino"], required=True)
    parser.add_argument("--selected-tag", default=None)
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only discover and verify the timm tag; do not load images or cache features.",
    )
    args = parser.parse_args()

    if args.verify_only:
        choice = resolve_choice(args.role, args.selected_tag)
        print(format_choice(choice))
        return

    out_dir = cache_features(
        data_root=args.data_root,
        role=args.role,
        output_root=args.output_root,
        selected_tag=args.selected_tag,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        overwrite=args.overwrite,
    )
    print(f"cached_dir={out_dir}")


if __name__ == "__main__":
    main()
