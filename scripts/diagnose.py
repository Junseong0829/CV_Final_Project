"""
derm7pt CBM 학습 실패 진단 스크립트 (읽기 전용 분석, 모델 변경 없음).

질문 3개에 답한다:
  Q1. task 자체가 가능한가?  -> GT 개념(28d) -> 병명 선형프로브 정확도 (완벽한 개념의 상한)
  Q2. 학습된 개념이 붕괴됐나? -> 예측 concept_probs 의 dim별 std, 그리고 개념별 balanced acc
  Q3. 예측 개념으로 병명 분리가 되나? -> 예측 개념(33d) -> 병명 선형프로브 정확도

선형프로브 = backbone/concept 고정 입력 위에 Linear 만 새로 학습 (torch, 의존성 없음).
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.derm7pt import Derm7PtDataset
from src.models.cbm_factory import UniversalFlexibleCBM

CKPT = "checkpoints/resnet50/derm7pt_baseline_full.pt"
LATENT = 5
device = "cuda" if torch.cuda.is_available() else "cpu"


def build(split):
    cfg = Derm7PtDataset.get_default_config()
    cfg["concept_config_path"] = "data/derm7pt/concept_config.json"
    return Derm7PtDataset(csv_path="data/derm7pt/meta/meta.csv",
                          image_dir="data/derm7pt/images", split=split, config=cfg)


@torch.no_grad()
def collect(model, ds):
    """이미지 -> (GT개념28, 예측개념33, 병명idx) 모아서 텐서로."""
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8)
    gt_c, pred_c, y = [], [], []
    for img, concepts, target in loader:
        img = img.to(device)
        _, clogits, _ = model(img)
        probs = torch.sigmoid(clogits)            # [B,33]
        gt_c.append(concepts.numpy())             # [B,28]
        pred_c.append(probs.cpu().numpy())        # [B,33]
        y.append(target.view(-1).long().numpy())
    return np.concatenate(gt_c), np.concatenate(pred_c), np.concatenate(y)


def linear_probe(Xtr, ytr, Xte, yte, num_classes, epochs=300, lr=0.05, wd=1e-4):
    """고정 feature 위에 Linear 만 학습 (full-batch Adam). train/test acc, balanced test acc 반환."""
    Xtr = torch.tensor(Xtr, dtype=torch.float32, device=device)
    Xte = torch.tensor(Xte, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.long, device=device)
    # class weight (inv-freq) 로 불균형 보정 — 학습 코드와 동일 취지
    counts = np.bincount(ytr, minlength=num_classes).astype(float)
    counts[counts == 0] = 1
    w = (1.0 / counts); w = w / w.sum() * num_classes
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    clf = nn.Linear(Xtr.shape[1], num_classes).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad(); loss = crit(clf(Xtr), ytr_t); loss.backward(); opt.step()
    clf.eval()
    with torch.no_grad():
        tr_pred = clf(Xtr).argmax(1).cpu().numpy()
        te_pred = clf(Xte).argmax(1).cpu().numpy()
    tr_acc = (tr_pred == ytr).mean()
    te_acc = (te_pred == yte).mean()
    # balanced (클래스별 평균)
    bals = [ (te_pred[yte==c]==c).mean() for c in range(num_classes) if (yte==c).sum()>0 ]
    return tr_acc, te_acc, float(np.mean(bals)), loss.item()


def main():
    tr_ds, te_ds = build("train"), build("test")
    num_sup = tr_ds.config["num_concepts"]          # 28
    num_classes = tr_ds.config["num_classes"]        # 20

    model = UniversalFlexibleCBM("timm","resnet50", num_concepts=num_sup+LATENT,
                                 num_classes=num_classes, pretrained=False)
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    model.to(device).eval()

    gtr, ptr, ytr = collect(model, tr_ds)
    gte, pte, yte = collect(model, te_ds)
    print(f"train {len(ytr)}  test {len(yte)}  | GT개념 {gtr.shape[1]}d  예측개념 {ptr.shape[1]}d  | {num_classes}클래스")
    print(f"가장 흔한 클래스 비율(다수클래스 baseline): test {np.bincount(yte).max()/len(yte)*100:.1f}%  | 랜덤 {100/num_classes:.1f}%")

    print("\n────────── Q1. task 가능성: GT개념(28d) → 병명 선형프로브 ──────────")
    a,b,c,l = linear_probe(gtr, ytr, gte, yte, num_classes)
    print(f"  train {a*100:.1f}% | test {b*100:.1f}% | balanced test {c*100:.1f}%  (완벽한 개념이면 이만큼 가능 = task 상한)")

    print("\n────────── Q2. 개념 붕괴 검사: 예측 concept_probs 통계 ──────────")
    # supervised 28 dim 만
    p_sup = ptr[:, :num_sup]
    dim_std = p_sup.std(0)
    dim_mean = p_sup.mean(0)
    print(f"  예측개념 dim별 std: min {dim_std.min():.4f} | mean {dim_std.mean():.4f} | max {dim_std.max():.4f}")
    print(f"  (std≈0 이면 모든 샘플에 같은 값 = 붕괴). std<0.02 인 dim 수: {(dim_std<0.02).sum()}/{num_sup}")
    print(f"  예측개념 dim별 mean: min {dim_mean.min():.4f} | max {dim_mean.max():.4f}")
    # latent 5 dim
    p_lat = ptr[:, num_sup:]
    print(f"  latent dim std: {np.round(p_lat.std(0),4).tolist()}")

    # 개념별 balanced 정확도 (categorical 그룹 argmax 로 평가) — 75% 가 majority collapse 인지 확인
    print("\n  [개념별 정확도] categorical 그룹 argmax vs GT argmax")
    info = te_ds.concept_features_info
    psup_te = pte[:, :num_sup]
    for f in info:
        s, n, name = f["start_idx"], f["num_feats"], f["name"]
        pred = psup_te[:, s:s+n].argmax(1)
        gt = gte[:, s:s+n].argmax(1)
        acc = (pred==gt).mean()
        # majority baseline: 항상 GT 최빈 클래스 찍기
        maj = np.bincount(gt, minlength=n).max()/len(gt)
        flag = "  ⚠️붕괴의심(=majority)" if acc <= maj + 0.02 else ""
        print(f"    {name:24s} acc {acc*100:5.1f}%  | majority {maj*100:5.1f}%{flag}")

    print("\n────────── Q3. 예측개념(33d) → 병명 선형프로브 ──────────")
    a,b,c,l = linear_probe(ptr, ytr, pte, yte, num_classes)
    print(f"  train {a*100:.1f}% | test {b*100:.1f}% | balanced test {c*100:.1f}%  (frozen 개념으로 새 선형분류기 최대 성능)")
    print(f"  → 이 값이 ~5%(랜덤)면 개념붕괴가 원인, 높으면 Phase2 분류기 학습설정이 원인")


if __name__ == "__main__":
    main()
