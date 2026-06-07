from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class CBMShape:
    batch_size: int
    num_patches: int
    feature_dim: int
    num_concepts: int
    num_classes: int


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError(
            "torch is required for the Concept Bottleneck head. Install PyTorch first."
        ) from exc
    return torch, nn, F


torch, nn, F = _require_torch()


@dataclass
class PatchCBMOutput:
    patch_concept_logits: torch.Tensor
    patch_concept_probs: torch.Tensor
    pool_weights: torch.Tensor
    concept_logits: torch.Tensor
    concept_probs: torch.Tensor
    class_logits: torch.Tensor


class PatchConceptBottleneck(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_concepts: int = 112,
        num_classes: int = 200,
        pooling: str = "attention",
    ) -> None:
        super().__init__()
        if pooling not in {"attention", "mean"}:
            raise ValueError("pooling must be either 'attention' or 'mean'")
        self.feature_dim = feature_dim
        self.num_concepts = num_concepts
        self.num_classes = num_classes
        self.pooling = pooling

        self.concept_head = nn.Linear(feature_dim, num_concepts)
        self.attention_head = nn.Linear(feature_dim, num_concepts)
        self.classifier = nn.Linear(num_concepts, num_classes)

    def forward(self, patch_features: torch.Tensor) -> PatchCBMOutput:
        if patch_features.ndim != 3:
            raise ValueError(
                "patch_features must have shape [batch, patches, feature_dim], "
                f"got {tuple(patch_features.shape)}"
            )
        if patch_features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Expected feature_dim={self.feature_dim}, got {patch_features.shape[-1]}"
            )

        patch_concept_logits = self.concept_head(patch_features)
        patch_concept_probs = torch.sigmoid(patch_concept_logits)

        if self.pooling == "attention":
            attention_logits = self.attention_head(patch_features)
            pool_weights = torch.softmax(attention_logits, dim=1)
        else:
            batch, patches, _ = patch_concept_logits.shape
            pool_weights = patch_concept_logits.new_full(
                (batch, patches, self.num_concepts),
                1.0 / patches,
            )

        concept_logits = (pool_weights * patch_concept_logits).sum(dim=1)
        concept_probs = torch.sigmoid(concept_logits)
        class_logits = self.classifier(concept_probs)
        return PatchCBMOutput(
            patch_concept_logits=patch_concept_logits,
            patch_concept_probs=patch_concept_probs,
            pool_weights=pool_weights,
            concept_logits=concept_logits,
            concept_probs=concept_probs,
            class_logits=class_logits,
        )

    def classify_from_concepts(self, concepts: torch.Tensor) -> torch.Tensor:
        return self.classifier(concepts)

    def intervene(
        self,
        predicted_concepts: torch.Tensor,
        true_concepts: torch.Tensor,
        concept_mask: torch.Tensor,
    ) -> torch.Tensor:
        concept_mask = concept_mask.to(dtype=torch.bool, device=predicted_concepts.device)
        intervened = torch.where(concept_mask, true_concepts, predicted_concepts)
        return self.classify_from_concepts(intervened)

    def classifier_l1_penalty(self) -> torch.Tensor:
        return self.classifier.weight.abs().sum()


def concept_bce_loss(concept_logits: torch.Tensor, concepts: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(concept_logits, concepts.float())


def class_ce_loss(class_logits: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(class_logits, class_ids.long())


def build_cbm(
    feature_dim: int,
    num_concepts: int = 112,
    num_classes: int = 200,
    pooling: str = "attention",
) -> PatchConceptBottleneck:
    return PatchConceptBottleneck(
        feature_dim=feature_dim,
        num_concepts=num_concepts,
        num_classes=num_classes,
        pooling=pooling,
    )


def shape_sanity(
    batch_size: int = 2,
    num_patches: int = 196,
    feature_dim: int = 768,
    num_concepts: int = 112,
    num_classes: int = 200,
) -> dict[str, tuple[int, ...]]:
    model = build_cbm(feature_dim, num_concepts, num_classes)
    features = torch.randn(batch_size, num_patches, feature_dim)
    output = model(features)
    return {
        "patch_concept_logits": tuple(output.patch_concept_logits.shape),
        "patch_concept_probs": tuple(output.patch_concept_probs.shape),
        "pool_weights": tuple(output.pool_weights.shape),
        "concept_logits": tuple(output.concept_logits.shape),
        "concept_probs": tuple(output.concept_probs.shape),
        "class_logits": tuple(output.class_logits.shape),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch-level CBM shape sanity check")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-patches", type=int, default=196)
    parser.add_argument("--feature-dim", type=int, default=768)
    parser.add_argument("--num-concepts", type=int, default=112)
    parser.add_argument("--num-classes", type=int, default=200)
    args = parser.parse_args()
    for name, shape in shape_sanity(
        batch_size=args.batch_size,
        num_patches=args.num_patches,
        feature_dim=args.feature_dim,
        num_concepts=args.num_concepts,
        num_classes=args.num_classes,
    ).items():
        print(f"{name}={shape}")


if __name__ == "__main__":
    main()
