from __future__ import annotations

import argparse
from pathlib import Path

from src.features.cache import inspect_feature_cache, iter_feature_shards
from src.models.cbm import PatchConceptBottleneck, class_ce_loss, concept_bce_loss
from src.train.sequential import resolve_device, set_seed


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch is required for training.") from exc
    return torch


def train_joint(
    feature_dir: Path,
    checkpoint_dir: Path,
    epochs: int,
    lr: float,
    concept_loss_weight: float,
    class_loss_weight: float,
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch in iter_feature_shards(feature_dir, resolved_device):
            optimizer.zero_grad(set_to_none=True)
            output = model(batch["patch_features"])
            concept_loss = concept_bce_loss(output.concept_logits, batch["concepts"])
            class_loss = class_ce_loss(output.class_logits, batch["class_id"])
            loss = concept_loss_weight * concept_loss + class_loss_weight * class_loss
            if l1_weight:
                loss = loss + l1_weight * model.classifier_l1_penalty()
            loss.backward()
            optimizer.step()
            batch_size = int(batch["class_id"].shape[0])
            total_loss += float(loss.detach().cpu()) * batch_size
            total_count += batch_size
        mean_loss = total_loss / max(total_count, 1)
        history.append(mean_loss)
        print(f"joint_epoch={epoch + 1} loss={mean_loss:.6f}")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out_file = checkpoint_dir / "joint_cbm.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "feature_dim": info.feature_dim,
            "num_concepts": num_concepts,
            "num_classes": num_classes,
            "history": history,
        },
        out_file,
    )
    print(f"checkpoint={out_file}")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Train joint patch-level CBM")
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("outputs/checkpoints"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--concept-loss-weight", type=float, default=1.0)
    parser.add_argument("--class-loss-weight", type=float, default=1.0)
    parser.add_argument("--l1-weight", type=float, default=1e-4)
    parser.add_argument("--num-concepts", type=int, default=112)
    parser.add_argument("--num-classes", type=int, default=200)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_joint(
        feature_dir=args.feature_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        lr=args.lr,
        concept_loss_weight=args.concept_loss_weight,
        class_loss_weight=args.class_loss_weight,
        l1_weight=args.l1_weight,
        num_concepts=args.num_concepts,
        num_classes=args.num_classes,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
