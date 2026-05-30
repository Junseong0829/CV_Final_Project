"""
체크포인트 평가: test set overall/balanced 정확도 + per-class + 개념→병명 가중치 히트맵.

사용:
  uv run python scripts/eval_model.py --checkpoint <path> [--grouped] [--out_dir results/<name>]
"""
import argparse, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data.derm7pt import Derm7PtDataset
from src.models.cbm_factory import UniversalFlexibleCBM

LATENT = 5
device = "cuda" if torch.cuda.is_available() else "cpu"


def build(split, grouped):
    cfg = Derm7PtDataset.get_default_config()
    cfg["concept_config_path"] = "data/derm7pt/concept_config.json"
    if grouped:
        cfg["group_diagnosis"] = True
    return Derm7PtDataset(csv_path="data/derm7pt/meta/meta.csv",
                          image_dir="data/derm7pt/images", split=split, config=cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--grouped", action="store_true")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    out = args.out_dir or os.path.join("results", os.path.splitext(os.path.basename(args.checkpoint))[0])
    os.makedirs(out, exist_ok=True)

    te = build("test", args.grouped)
    tr = build("train", args.grouped)            # 다수클래스 baseline 참고용
    num_sup = te.config["num_concepts"]
    num_classes = te.config["num_classes"]
    idx2name = {v: k for k, v in te.target_to_idx.items()}
    class_names = [idx2name[i] for i in range(num_classes)]
    concept_names = list(te.config["concepts_flat"]) + [f"latent_{i}" for i in range(LATENT)]

    model = UniversalFlexibleCBM("timm", "resnet50", num_concepts=num_sup + LATENT,
                                 num_classes=num_classes, pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.to(device).eval()

    loader = DataLoader(te, batch_size=64, shuffle=False, num_workers=8)
    yp, yt = [], []
    with torch.no_grad():
        for img, _, target in loader:
            logits, _, _ = model(img.to(device))
            yp.append(logits.argmax(1).cpu().numpy())
            yt.append(target.view(-1).long().numpy())
    yp, yt = np.concatenate(yp), np.concatenate(yt)

    rows = []
    for i in range(num_classes):
        m = yt == i; sup = int(m.sum())
        acc = float((yp[m] == i).mean()) if sup else float("nan")
        rows.append({"class_idx": i, "name": class_names[i], "support": sup, "accuracy": acc})
    per = pd.DataFrame(rows).sort_values("support", ascending=False)
    per.to_csv(os.path.join(out, "per_class_accuracy.csv"), index=False)

    overall = float((yp == yt).mean())
    valid = per.dropna(subset=["accuracy"])
    balanced = float(valid["accuracy"].mean())
    maj = np.bincount(yt).max() / len(yt)

    print(f"\n=== {os.path.basename(args.checkpoint)}  ({'5-class grouped' if args.grouped else f'{num_classes}-class'}) ===")
    print(per.to_string(index=False, formatters={"accuracy": lambda x: f"{x*100:5.1f}%" if pd.notna(x) else "  n/a"}))
    print(f"\n  Overall  : {overall*100:5.2f}%   (다수클래스 baseline {maj*100:.1f}%)")
    print(f"  Balanced : {balanced*100:5.2f}%   (랜덤 {100/num_classes:.1f}%)  ← 불균형 공정 지표")

    # 개념->병명 가중치 히트맵
    W = model.classifier_head.weight.detach().cpu().numpy()
    pd.DataFrame(W, index=class_names, columns=concept_names).to_csv(os.path.join(out, "concept_disease_weights.csv"))
    fig, axx = plt.subplots(figsize=(14, max(3, 0.45 * num_classes + 2)))
    vmax = np.abs(W).max()
    im = axx.imshow(W, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axx.set_xticks(range(len(concept_names))); axx.set_xticklabels(concept_names, rotation=90, fontsize=7)
    axx.set_yticks(range(num_classes)); axx.set_yticklabels(class_names, fontsize=9)
    axx.axvline(num_sup - 0.5, color="black", lw=1.5, ls="--")
    axx.set_title(f"{os.path.basename(args.checkpoint)}\nclassifier_head weights: diagnosis x concept (점선 우측=latent)", fontsize=10)
    fig.colorbar(im, ax=axx, fraction=0.025); fig.tight_layout()
    fig.savefig(os.path.join(out, "concept_disease_weights.png"), dpi=130)
    print(f"  saved -> {out}/")
    return overall, balanced, maj


if __name__ == "__main__":
    main()
