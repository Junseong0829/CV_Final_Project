from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from typing import Iterable


SUPERVISED_PATTERNS = (
    "deit_base_patch16_224*",
    "vit_base_patch16_224*in1k*",
)
DINO_PATTERNS = ("vit_base_patch16_224*dino*",)


@dataclass(frozen=True)
class BackboneChoice:
    role: str
    tag: str
    candidates: tuple[str, ...]
    patch_size: tuple[int, int]
    image_size: tuple[int, int]
    grid_size: tuple[int, int]
    feature_dim: int
    default_cfg: dict


def _require_timm():
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "timm is required for backbone discovery. Install dependencies from "
            "requirements.txt after installing PyTorch."
        ) from exc
    return timm


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch is required for ViT feature extraction. Install a CUDA or CPU "
            "build from https://pytorch.org/get-started/locally/."
        ) from exc
    return torch


def sanitize_model_tag(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)


def list_pretrained_candidates(patterns: Iterable[str]) -> tuple[str, ...]:
    timm = _require_timm()
    models = timm.list_models(pretrained=True)
    candidates = {
        model
        for pattern in patterns
        for model in models
        if fnmatch.fnmatch(model, pattern)
    }
    return tuple(sorted(candidates))


def _rank_supervised(tag: str) -> tuple[int, str]:
    score = 0
    if tag.startswith("deit_base_patch16_224"):
        score -= 100
    if "distilled" in tag:
        score += 25
    if "in1k" in tag or "fb_in1k" in tag:
        score -= 10
    if "384" in tag:
        score += 50
    return score, tag


def _rank_dino(tag: str) -> tuple[int, str]:
    score = 0
    if "dino" in tag:
        score -= 100
    if tag.startswith("vit_base_patch16_224"):
        score -= 50
    if "384" in tag:
        score += 50
    return score, tag


def select_backbone_tag(role: str, patterns: Iterable[str] | None = None) -> tuple[str, tuple[str, ...]]:
    if role not in {"supervised", "dino"}:
        raise ValueError("role must be either 'supervised' or 'dino'")
    if patterns is None:
        patterns = SUPERVISED_PATTERNS if role == "supervised" else DINO_PATTERNS
    candidates = list_pretrained_candidates(patterns)
    if not candidates:
        raise RuntimeError(
            f"No pretrained timm candidates found for {role} with patterns {list(patterns)}."
        )
    rank = _rank_supervised if role == "supervised" else _rank_dino
    return sorted(candidates, key=rank)[0], candidates


def verify_backbone_tag(role: str, tag: str, candidates: Iterable[str] = ()) -> BackboneChoice:
    timm = _require_timm()
    model = timm.create_model(tag, pretrained=False)
    patch_embed = getattr(model, "patch_embed", None)
    if patch_embed is None:
        raise RuntimeError(f"{tag} does not expose patch_embed metadata.")

    patch_size = tuple(getattr(patch_embed, "patch_size", ()))
    image_size = tuple(getattr(patch_embed, "img_size", ()))
    grid_size = tuple(getattr(patch_embed, "grid_size", ()))
    feature_dim = int(getattr(model, "num_features", 0))

    if patch_size != (16, 16):
        raise RuntimeError(f"{tag} has patch size {patch_size}, expected (16, 16).")
    if image_size != (224, 224):
        raise RuntimeError(f"{tag} has image size {image_size}, expected (224, 224).")
    if grid_size != (14, 14):
        raise RuntimeError(f"{tag} has grid size {grid_size}, expected (14, 14).")
    if feature_dim <= 0:
        raise RuntimeError(f"{tag} did not expose a valid feature dimension.")

    return BackboneChoice(
        role=role,
        tag=tag,
        candidates=tuple(candidates),
        patch_size=patch_size,
        image_size=image_size,
        grid_size=grid_size,
        feature_dim=feature_dim,
        default_cfg=dict(getattr(model, "default_cfg", {}) or {}),
    )


def discover_and_verify(role: str, patterns: Iterable[str] | None = None) -> BackboneChoice:
    selected, candidates = select_backbone_tag(role, patterns)
    return verify_backbone_tag(role, selected, candidates)


def build_data_transform(tag: str):
    timm = _require_timm()
    model = timm.create_model(tag, pretrained=False)
    data_config = timm.data.resolve_model_data_config(model)
    return timm.data.create_transform(**data_config, is_training=False)


class FrozenPatchBackbone:
    def __init__(self, tag: str, pretrained: bool = True) -> None:
        torch = _require_torch()
        timm = _require_timm()
        self.torch = torch
        self.model = timm.create_model(tag, pretrained=pretrained)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.choice = verify_backbone_tag("custom", tag)

    def to(self, device):
        self.model.to(device)
        return self

    def __call__(self, images):
        return self.forward(images)

    def forward(self, images):
        with self.torch.no_grad():
            features = self.model.forward_features(images)
        if features.ndim == 4:
            batch, channels, height, width = features.shape
            return features.reshape(batch, channels, height * width).transpose(1, 2)
        if features.ndim != 3:
            raise RuntimeError(f"Expected 3D or 4D features, got shape {tuple(features.shape)}.")

        prefix_tokens = int(getattr(self.model, "num_prefix_tokens", 1))
        patch_tokens = features[:, prefix_tokens:, :]
        expected_patches = self.choice.grid_size[0] * self.choice.grid_size[1]
        if patch_tokens.shape[1] != expected_patches:
            raise RuntimeError(
                f"{self.choice.tag} returned {patch_tokens.shape[1]} patch tokens, "
                f"expected {expected_patches}."
            )
        return patch_tokens


def format_choice(choice: BackboneChoice) -> str:
    lines = [
        f"role={choice.role}",
        f"selected_tag={choice.tag}",
        f"num_candidates={len(choice.candidates)}",
        f"patch_size={choice.patch_size}",
        f"image_size={choice.image_size}",
        f"grid_size={choice.grid_size}",
        f"feature_dim={choice.feature_dim}",
    ]
    if choice.candidates:
        lines.append(f"candidates={list(choice.candidates[:10])}")
    return "\n".join(lines)
