from __future__ import annotations

import argparse
from pathlib import Path

from src.features.cache import iter_feature_shards
from src.models.cbm import PatchConceptBottleneck
from src.train.sequential import resolve_device


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch is required for evaluation.") from exc
    return torch


def load_cbm_checkpoint(checkpoint: str | Path, device: str) -> PatchConceptBottleneck:
    torch = _require_torch()
    payload = torch.load(checkpoint, map_location=device)
    model = PatchConceptBottleneck(
        feature_dim=int(payload["feature_dim"]),
        num_concepts=int(payload["num_concepts"]),
        num_classes=int(payload["num_classes"]),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model


def _f1_from_counts(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return 2 * tp / denom.clamp(min=1.0)


def evaluate_checkpoint(
    checkpoint: str | Path,
    feature_dir: str | Path,
    device: str = "auto",
    threshold: float = 0.5,
) -> dict[str, float]:
    torch = _require_torch()
    resolved_device = resolve_device(device)
    model = load_cbm_checkpoint(checkpoint, resolved_device)

    total = 0
    correct = 0
    intervened_correct = 0
    corrected_by_intervention = 0
    base_incorrect = 0
    tp = None
    fp = None
    fn = None

    with torch.no_grad():
        for batch in iter_feature_shards(feature_dir, resolved_device):
            output = model(batch["patch_features"])
            pred_class = output.class_logits.argmax(dim=1)
            labels = batch["class_id"].long()
            is_correct = pred_class.eq(labels)
            correct += int(is_correct.sum().item())

            true_concepts = batch["concepts"].float()
            intervened_logits = model.classify_from_concepts(true_concepts)
            intervened_pred = intervened_logits.argmax(dim=1)
            is_intervened_correct = intervened_pred.eq(labels)
            intervened_correct += int(is_intervened_correct.sum().item())
            base_wrong = ~is_correct
            base_incorrect += int(base_wrong.sum().item())
            corrected_by_intervention += int((base_wrong & is_intervened_correct).sum().item())

            concept_pred = output.concept_probs.ge(threshold)
            concept_true = true_concepts.ge(0.5)
            batch_tp = (concept_pred & concept_true).sum(dim=0)
            batch_fp = (concept_pred & ~concept_true).sum(dim=0)
            batch_fn = (~concept_pred & concept_true).sum(dim=0)
            if tp is None:
                tp, fp, fn = batch_tp, batch_fp, batch_fn
            else:
                tp += batch_tp
                fp += batch_fp
                fn += batch_fn
            total += int(labels.shape[0])

    concept_f1 = _f1_from_counts(tp.float(), fp.float(), fn.float())
    return {
        "top1_accuracy": correct / max(total, 1),
        "concept_macro_f1": float(concept_f1.mean().item()),
        "intervened_top1_accuracy": intervened_correct / max(total, 1),
        "intervention_correction_rate": corrected_by_intervention / max(base_incorrect, 1),
        "num_examples": float(total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a patch-level CBM checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    metrics = evaluate_checkpoint(
        checkpoint=args.checkpoint,
        feature_dir=args.feature_dir,
        device=args.device,
        threshold=args.threshold,
    )
    for key, value in metrics.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
