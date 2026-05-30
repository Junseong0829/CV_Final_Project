# derm7pt CBM 베이스라인 진단 & 개선 리포트

작성: 2026-05-30 (자동 진단/개선 세션). 브랜치 `junseong`. **GitHub push 안 함, 코드 변경은 모두 opt-in(기본 동작 보존).**

---

## 1. 처음 상태: 학습이 실패하고 있었다

derm7pt를 받아 기본 설정(`configs/derm7pt_train_config.yaml`, 20클래스, two-phase)으로 학습했더니
**병명 정확도가 20 epoch 내내 ~5%에 정체**(20클래스 랜덤=5%). Train target loss ≈ ln(20)=3.0 → 사실상 균등예측.

### 진단 (scripts/diagnose.py)
선형프로브로 원인을 분리:

| 검사 | 결과 | 해석 |
|---|---|---|
| GT개념(28d)→병명 상한 | test 24.6% / **balanced 32.1%** | 20클래스는 *완벽한 개념*으로도 어렵다 |
| 예측 concept_probs 붕괴? | std 0.025~0.22 (붕괴는 아님) | 개념은 학습됨, 단 대부분 majority 수준으로 약함 |
| 예측개념(33d)→병명 프로브 | test 8.9% | frozen 개념으로도 8.9% 가능한데 |
| **학습된 분류기 실제** | **5.5%** | ← 프로브(8.9%)보다도, 다수클래스(39.5%)보다도 **못함** |

**근본 원인 2개:**
1. **Phase 2 과소적합 (버그)**: two-phase 학습이 backbone/concept를 동결하고 분류기 head만 `head_lr=0.001`(cosine→1e-6, 140스텝)+dropout으로 학습 → 선형 head가 전혀 적합 안 됨. 팀원의 `implement two-phase learning` 커밋 이전의 joint 학습에선 없던 문제.
2. **20클래스 task 자체가 부적합**: 7개 개념으로 20개 fine-grained 병명 + 극심한 불균형(clark nevus 399 vs melanoma 1). GT개념으로도 balanced 32%.

---

## 2. 개선 (모두 opt-in, 기본값 off → 기존/타 데이터셋 동작 불변)

| 개선 | 내용 | 파일 |
|---|---|---|
| **진단 그룹핑** | 20 fine diagnosis → 5 임상그룹 NEV/MEL/BCC/MISC/SK (Kawahara 표준) | `src/data/derm7pt.py` (`group_diagnosis`) |
| **joint 학습모드** | end-to-end `loss_t + λ·loss_c` 동시학습 → Phase2 과소적합 구조적 회피 | `main.py` (`training_mode: joint`) |
| **balanced 체크포인트 선택** | val balanced-acc로 best 선택 → 다수클래스(NEV) 붕괴 방지, 흑색종 탐지 우선 | `main.py train_joint` |
| **데이터 증강** | train flip/rotation/jitter (피부경=방향무관) → 413장 과적합 완화 | `src/data/derm7pt.py` (`augment`, train만, 캐시 자동 off) |

설정: `configs/derm7pt_grouped_joint_config.yaml`

---

## 3. 결과 (test set, 5클래스)

| 설정 | Overall | **Balanced** | MEL(흑색종) |
|---|---|---|---|
| 깨진 베이스라인 (20cls, two-phase) | 7.1% | 5.6% (랜덤5%) | — |
| two-phase + 그룹핑 | 26.1% | 18.0% (랜덤20%) | 42.6% |
| **joint + 그룹핑** | 46.8% | 30.7% | 31.7% |
| **joint + 그룹핑 + 증강** ⭐ | 48.1% | **36.5%** | 32.7% |
| *(참고) GT개념 상한* | 51.6% | *57.7%* | — |

- **balanced 5.6% → 36.5%** (랜덤 20%, 완벽개념 상한 57.7%의 약 44% 격차 회복).
- 모든 클래스가 비자명하게 탐지: NEV 60.7 / MEL 32.7 / MISC 40.0 / BCC 43.8 / SK 5.3%.
- **two-phase는 그룹핑을 해도 balanced 18%(랜덤 이하)** → Phase2 과소적합이 핵심 버그였음이 확정. joint가 진짜 해결책.
- Overall이 majority(55%)보다 낮은 건 의도된 것: class-weight+balanced선택으로 다수 NEV를 일부 양보해 소수(흑색종 등)를 잡음.

---

## 4. Audit 인사이트 (발표 소재)

`results/derm7pt_grouped_joint_aug/concept_disease_weights.png` — classifier_head 가중치 [병명×개념].
**학습된 개념→병명 연관이 임상지식과 부분적으로만 일치:**
- ✅ BCC ← regression(blue/combinations), MEL ← vascular within regression (그럴듯)
- ❌ NEV(양성) +근거에 `blue_whitish_veil_present` — 임상상 blue-whitish veil은 **흑색종 신호**인데 양성 쪽으로 학습됨 (틀린 설명)
- ⚠️ MEL이 latent(라벨없는) dim에 크게 의존 → 7개 명명 개념만으론 흑색종 근거가 부족(concept incompleteness)

→ "모델의 설명이 진짜인가"라는 프로젝트 audit 주제의 직접 증거.

---

## 5. 남은 한계 / 다음 단계
- 데이터 413장(train)으로 과적합 잔존. 증강 외에 backbone 부분동결/더 강한 정규화 여지.
- SK(test 19장) 등 초소수 클래스는 여전히 약함.
- 다음: ① 누설검사(soft vs hard 개념) ② 병명별 근거 히트맵(개념히트맵×가중치) ③ Grad-CAM vs CBM 비교 — 모두 이 작동하는 체크포인트 위에서 바로 가능.

## 재현 명령
```bash
# 개선 베이스라인 학습 (joint+그룹핑+증강)
uv run python main.py --config_path configs/derm7pt_grouped_joint_config.yaml --use_wandb false

# 평가 (per-class + 개념→병명 가중치)
PYTHONPATH=. uv run python scripts/eval_model.py \
  --checkpoint checkpoints/resnet50/derm7pt_grouped_joint_aug.pt --grouped

# 진단 재현
PYTHONPATH=. uv run python scripts/diagnose.py          # 20클래스 실패 원인
PYTHONPATH=. uv run python scripts/diagnose_grouped.py  # 5클래스 상한
```
