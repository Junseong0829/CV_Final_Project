from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch is required to load cached feature shards.") from exc
    return torch


@dataclass(frozen=True)
class FeatureCacheInfo:
    feature_dir: Path
    num_shards: int
    num_records: int
    first_shape: tuple[int, ...]
    feature_dim: int
    num_patches: int


def list_feature_shards(feature_dir: str | Path) -> tuple[Path, ...]:
    root = Path(feature_dir)
    index_file = root / "index.json"
    if index_file.is_file():
        index = json.loads(index_file.read_text(encoding="utf-8"))
        return tuple(root / entry["file"] for entry in index["batches"])
    return tuple(sorted(root.glob("batch_*.pt")))


def inspect_feature_cache(feature_dir: str | Path) -> FeatureCacheInfo:
    torch = _require_torch()
    root = Path(feature_dir)
    shards = list_feature_shards(root)
    if not shards:
        raise FileNotFoundError(f"No batch_*.pt feature shards found in {root}.")
    first = torch.load(shards[0], map_location="cpu")
    shape = tuple(first["patch_features"].shape)
    if len(shape) != 3:
        raise RuntimeError(f"Expected patch_features [B,P,C], got {shape}.")

    index_file = root / "index.json"
    if index_file.is_file():
        index = json.loads(index_file.read_text(encoding="utf-8"))
        num_records = sum(int(entry["count"]) for entry in index["batches"])
    else:
        num_records = 0
        for shard in shards:
            payload = torch.load(shard, map_location="cpu")
            num_records += int(payload["patch_features"].shape[0])

    return FeatureCacheInfo(
        feature_dir=root,
        num_shards=len(shards),
        num_records=num_records,
        first_shape=shape,
        feature_dim=shape[-1],
        num_patches=shape[1],
    )


def iter_feature_shards(
    feature_dir: str | Path,
    device: str = "cpu",
) -> Iterator[dict]:
    torch = _require_torch()
    for shard in list_feature_shards(feature_dir):
        payload = torch.load(shard, map_location="cpu")
        yield {
            "patch_features": payload["patch_features"].to(device),
            "image_id": payload["image_id"].to(device),
            "class_id": payload["class_id"].to(device),
            "concepts": payload["concepts"].to(device),
            "path": payload.get("path", []),
            "source": shard,
        }
