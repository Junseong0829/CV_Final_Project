from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.features.cache import inspect_feature_cache, iter_feature_shards
from src.models.cbm import PatchConceptBottleneck, class_ce_loss, concept_bce_loss


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch is required for training.") from exc
    return torch


def resolve_device(device: str) -> str:
    torch = _require_torch()
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def set_seed(seed: int) -> None:
    torch = _require_torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_requires_grad(parameters, value: bool) -> None:
    for parameter in parameters:
        parameter.requires_grad_(value)


def load_concept_subset_metadata(feature_dir: Path) -> dict:
    metadata_file = feature_dir / "concept_subset.json"
    if not metadata_file.is_file():
        return {}
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    return {
        "concept_subset_name": metadata.get("name"),
        "concept_indices": list(metadata["concept_indices"]),
        "attribute_indices": list(metadata["attribute_indices"]),
        "attribute_names": list(metadata["attribute_names"]),
        "selection": metadata.get("selection", {}),
    }


def train_concept_stage(
    model: PatchConceptBottleneck,
    feature_dir: Path,
    epochs: int,
    lr: float,
    device: str,
) -> list[float]:
    torch = _require_torch()
    set_requires_grad(model.concept_head.parameters(), True)
    set_requires_grad(model.attention_head.parameters(), True)
    set_requires_grad(model.classifier.parameters(), False)
    optimizer = torch.optim.AdamW(
        list(model.concept_head.parameters()) + list(model.attention_head.parameters()),
        lr=lr,
    )
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch in iter_feature_shards(feature_dir, device):
            optimizer.zero_grad(set_to_none=True)
            output = model(batch["patch_features"])
            loss = concept_bce_loss(output.concept_logits, batch["concepts"])
            loss.backward()
            optimizer.step()
            batch_size = int(batch["class_id"].shape[0])
            total_loss += float(loss.detach().cpu()) * batch_size
            total_count += batch_size
        mean_loss = total_loss / max(total_count, 1)
        history.append(mean_loss)
        print(f"concept_epoch={epoch + 1} loss={mean_loss:.6f}")
    return history


def train_classifier_stage(
    model: PatchConceptBottleneck,
    feature_dir: Path,
    epochs: int,
    lr: float,
    l1_weight: float,
    device: str,
) -> list[float]:
    torch = _require_torch()
    set_requires_grad(model.concept_head.parameters(), False)
    set_requires_grad(model.attention_head.parameters(), False)
    set_requires_grad(model.classifier.parameters(), True)
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch in iter_feature_shards(feature_dir, device):
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                concept_probs = model(batch["patch_features"]).concept_probs
            class_logits = model.classify_from_concepts(concept_probs)
            loss = class_ce_loss(class_logits, batch["class_id"])
            if l1_weight:
                loss = loss + l1_weight * model.classifier_l1_penalty()
            loss.backward()
            optimizer.step()
            batch_size = int(batch["class_id"].shape[0])
            total_loss += float(loss.detach().cpu()) * batch_size
            total_count += batch_size
        mean_loss = total_loss / max(total_count, 1)
        history.append(mean_loss)
        print(f"classifier_epoch={epoch + 1} loss={mean_loss:.6f}")
    return history


def train_sequential(
    feature_dir: Path,
    checkpoint_dir: Path,
    concept_epochs: int,
    classifier_epochs: int,
    concept_lr: float,
    classifier_lr: float,
    l1_weight: float,
    num_concepts: int,
    num_classes: int,
    device: str,
    seed: int,
) -> Path:
    torch = _require_torch()
    set_seed(seed)
    resolved_device = resolve_device(device)
    info = inspect_feature_cache(feature_dir)
    print(info)

    model = PatchConceptBottleneck(
        feature_dim=info.feature_dim,
        num_concepts=num_concepts,
        num_classes=num_classes,
    ).to(resolved_device)

    concept_history = train_concept_stage(
        model, feature_dir, concept_epochs, concept_lr, resolved_device
    )
    classifier_history = train_classifier_stage(
        model, feature_dir, classifier_epochs, classifier_lr, l1_weight, resolved_device
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out_file = checkpoint_dir / "sequential_cbm.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "feature_dim": info.feature_dim,
            "num_concepts": num_concepts,
            "num_classes": num_classes,
            "concept_history": concept_history,
            "classifier_history": classifier_history,
            **load_concept_subset_metadata(feature_dir),
        },
        out_file,
    )
    print(f"checkpoint={out_file}")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sequential patch-level CBM")
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("outputs/checkpoints"))
    parser.add_argument("--concept-epochs", type=int, default=20)
    parser.add_argument("--classifier-epochs", type=int, default=20)
    parser.add_argument("--concept-lr", type=float, default=3e-4)
    parser.add_argument("--classifier-lr", type=float, default=1e-3)
    parser.add_argument("--l1-weight", type=float, default=1e-4)
    parser.add_argument("--num-concepts", type=int, default=112)
    parser.add_argument("--num-classes", type=int, default=200)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_sequential(
        feature_dir=args.feature_dir,
        checkpoint_dir=args.checkpoint_dir,
        concept_epochs=args.concept_epochs,
        classifier_epochs=args.classifier_epochs,
        concept_lr=args.concept_lr,
        classifier_lr=args.classifier_lr,
        l1_weight=args.l1_weight,
        num_concepts=args.num_concepts,
        num_classes=args.num_classes,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
