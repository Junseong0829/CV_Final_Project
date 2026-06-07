# Interpretable Image Classification 보고서 초안

## 1. 프로젝트 개요

이 프로젝트의 목표는 이미지 분류 모델이 어떤 근거로 판단했는지 사람이 이해할 수 있게 만드는 것이다. 일반적인 이미지 분류 모델은 입력 이미지를 보고 바로 클래스 확률을 출력하기 때문에, 모델이 왜 특정 새 종으로 분류했는지 설명하기 어렵다. 본 프로젝트에서는 이러한 블랙박스 문제를 줄이기 위해 Concept Bottleneck Model, 즉 CBM 구조를 사용했다.

CBM은 모델이 바로 클래스를 예측하지 않고, 먼저 사람이 이름 붙일 수 있는 중간 개념을 예측하도록 만든다. 예를 들어 CUB 새 이미지에서는 `bill shape`, `wing color`, `belly pattern`, `tail pattern` 같은 속성이 중간 개념이 된다. 이후 최종 분류기는 이 개념 점수들을 입력으로 받아 200개 새 종 중 하나를 예측한다. 이렇게 하면 모델이 어떤 개념을 보고 판단했는지, 그 개념이 어느 위치에서 활성화되었는지, 그리고 개념이 최종 분류에 얼마나 영향을 주었는지 분석할 수 있다.

## 2. 처음 아이디어와 연구 질문

처음 아이디어는 "이미지 분류 성능만 보는 것이 아니라, 모델이 보는 근거도 비교해보자"는 것이었다. 특히 사전학습 방식이 모델의 해석 가능성에 영향을 줄 수 있는지 확인하고자 했다.

비교하고자 한 핵심 질문은 다음과 같다.

> 자기지도학습 기반 DINO ViT가 지도학습 기반 supervised ViT보다 더 해석 가능한 특징을 제공하는가?

이 질문을 검증하기 위해 두 백본 모델은 최대한 동일한 조건으로 맞췄다. 둘 다 ViT-B/16 구조를 사용하고, 입력 크기는 224, patch size는 16으로 맞췄다. 차이는 사전학습 방식 하나로 제한했다. 하나는 ImageNet-1k로 지도학습된 DeiT 계열 ViT이고, 다른 하나는 ImageNet-1k로 자기지도학습된 DINO ViT이다.

## 3. 사용한 데이터셋

데이터셋은 CUB-200-2011을 사용했다. 이 데이터셋은 새 200종에 대한 이미지 11,788장을 포함하고 있으며, 각 이미지에는 클래스 라벨뿐 아니라 bounding box, part 좌표, attribute 라벨이 함께 제공된다.

이 데이터셋을 선택한 이유는 단순 분류 정확도뿐 아니라 localization 평가도 가능하기 때문이다. 모델이 `beak`, `wing`, `belly`, `tail` 같은 개념을 예측했다면, 해당 개념의 heatmap이 실제 새의 부위 근처에 위치하는지도 측정할 수 있다.

본 프로젝트에서 사용한 데이터 구성은 다음과 같다.

| 항목 | 값 |
| --- | ---: |
| 전체 이미지 수 | 11,788 |
| 학습 이미지 수 | 5,994 |
| 테스트 이미지 수 | 5,794 |
| 클래스 수 | 200 |
| 사용한 개념 수 | 112 |
| 입력 이미지 크기 | 224 x 224 |
| ViT patch grid | 14 x 14 |

개념 라벨은 CUB의 312개 attribute를 그대로 사용하지 않고, 기존 CBM 프로토콜에서 쓰는 112개 attribute 목록을 사용했다. 이는 너무 sparse하거나 불안정한 attribute를 제외하고, 비교적 일관된 개념만 사용하기 위한 선택이다.

## 4. 모델 설계

전체 모델은 frozen ViT 백본과 patch-level CBM head로 구성했다.

### 4.1 Frozen ViT 백본

두 백본 모두 fine-tuning하지 않고 frozen 상태로 사용했다. 즉, ViT 자체의 가중치는 학습하지 않고 고정했다. 이렇게 한 이유는 사전학습 방식의 차이를 비교하기 위해서다. 백본까지 함께 fine-tuning하면 DINO와 supervised의 차이가 사전학습 때문인지, 이후 학습 과정 때문인지 분리하기 어려워진다.

검증된 백본은 다음과 같다.

| 역할 | timm 태그 | 구조 | patch grid | feature dim |
| --- | --- | --- | ---: | ---: |
| 지도학습 백본 | `deit_base_patch16_224.fb_in1k` | ViT-B/16 | 14 x 14 | 768 |
| 자기지도 백본 | `vit_base_patch16_224.dino` | ViT-B/16 | 14 x 14 | 768 |

처음부터 timm 태그를 하드코딩하지 않고, `timm.list_models(pretrained=True)`에서 실제 존재하는 후보를 검색한 뒤 patch size와 grid size를 확인했다. 이를 통해 두 모델이 같은 입력 크기와 같은 patch 구조를 가진다는 것을 확인했다.

### 4.2 Patch-level Concept Bottleneck

일반적인 CBM은 이미지 전체 feature 하나로 개념을 예측할 수 있다. 하지만 이 프로젝트에서는 ViT의 patch token을 활용했다. 224 x 224 이미지를 ViT-B/16에 넣으면 14 x 14, 즉 196개의 patch token이 나온다. 각 patch token마다 112개 개념을 예측하도록 만들었다.

구조는 다음과 같다.

```text
image
-> frozen ViT-B/16
-> 196 patch tokens
-> per-patch concept prediction
-> concept heatmap
-> spatial pooling
-> 112-dimensional concept bottleneck
-> sparse linear classifier
-> 200-way bird classification
```

이 구조의 장점은 개념별 heatmap이 자연스럽게 나온다는 점이다. 예를 들어 `has_bill_shape::hooked_seabird`라는 개념이 있다면, 이 개념 점수가 이미지의 어느 patch에서 높았는지 볼 수 있다. 이 heatmap을 이용해 bbox foreground accuracy와 part pointing-game accuracy를 계산했다.

### 4.3 Sequential 학습과 Joint 학습

두 가지 학습 방식을 시도했다.

첫 번째는 sequential 학습이다. 먼저 concept predictor를 학습하고, 이후 예측된 concept representation을 기반으로 classifier를 학습한다. 이 방식은 CBM의 기본적인 해석 가능성을 잘 유지하는 방식이므로 메인 실험으로 사용했다.

두 번째는 joint 학습이다. concept loss와 class loss를 동시에 최적화한다. 이 방식은 정확도가 올라갈 가능성이 있지만, concept bottleneck을 우회하거나 concept fidelity가 떨어질 수 있다. 본 프로젝트에서는 joint를 추가 ablation으로 한 번 실행했다.

## 5. 구현 과정

프로젝트는 다음 순서로 구현했다.

1. 폴더 구조, `README.md`, `requirements.txt`, `configs/default.yaml`을 만들었다.
2. CUB 데이터 모듈을 구현했다. `images.txt`, `image_class_labels.txt`, `train_test_split.txt`, `image_attribute_labels.txt`, `bounding_boxes.txt`, `parts/part_locs.txt`를 읽어 이미지별 클래스, concept, bbox, part 좌표를 구성했다.
3. timm에서 supervised ViT와 DINO ViT 후보를 검색하고, 실제 patch size와 grid size를 검증했다.
4. frozen ViT feature를 한 번만 추출해서 `outputs/features`에 캐싱했다. 이렇게 해서 이후 CBM 학습과 평가는 ViT를 반복 실행하지 않고 cached feature만 사용하도록 했다.
5. patch-level CBM head를 구현했다. per-patch concept prediction, attention pooling, concept bottleneck, sparse linear classifier를 포함했다.
6. sequential 학습과 joint 학습 스크립트를 구현하고 실행했다.
7. classification accuracy, concept macro-F1, test-time intervention, bbox foreground accuracy, part pointing-game accuracy를 평가했다.
8. concept heatmap figure를 생성해 supervised와 DINO의 정성 비교가 가능하도록 했다.

## 6. 실행 환경과 확인 사항

실험은 Windows 데스크탑 환경에서 진행했다.

| 항목 | 값 |
| --- | --- |
| CPU | AMD Ryzen 7 7800X3D |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER |
| Python | 3.11.9 |
| PyTorch | `2.11.0+cu128` |
| timm | `1.0.27` |
| CUDA 사용 가능 여부 | True |

처음에는 Python 실행 경로와 venv 설정이 제대로 잡히지 않아 `python`, `pip` 명령이 바로 동작하지 않았다. 이후 Python 3.11을 확인하고, 프로젝트 venv에 PyTorch CUDA wheel과 필요한 패키지를 설치했다. 최종적으로 GPU가 `NVIDIA GeForce RTX 4070 Ti SUPER`로 정상 인식되는 것을 확인했다.

데이터 sanity check 결과는 다음과 같다.

```text
num_images=11788
num_train=5994
num_test=5794
num_classes=200
num_standard_concepts=112
first_visible_part=beak:(312.0, 182.0)
```

## 7. 평가 지표

본 프로젝트에서는 단순 정확도만 보지 않고, 해석 가능성과 관련된 지표를 함께 사용했다.

| 지표 | 의미 |
| --- | --- |
| Top-1 accuracy | 최종 새 종 분류 정확도 |
| Concept macro-F1 | 112개 concept 예측이 정답 concept와 얼마나 잘 맞는지 |
| Intervention top-1 | 예측 concept를 정답 concept로 바꿨을 때의 분류 정확도 |
| Intervention correction | 원래 틀린 샘플 중 concept intervention으로 맞게 바뀐 비율 |
| BBox foreground accuracy | concept heatmap peak가 새 bounding box 안에 들어가는 비율 |
| Part pointing-game | concept heatmap peak가 해당 part 좌표 근처에 위치하는 비율 |

intervention 지표는 CBM에서 특히 중요하다. 만약 모델이 실제로 concept bottleneck에 의존한다면, 예측 concept를 정답 concept로 바꿨을 때 최종 분류가 개선되어야 한다. 반대로 intervention을 해도 성능이 거의 변하지 않는다면, 모델이 concept를 제대로 사용하지 않는다고 볼 수 있다.

## 8. 실험 결과

### 8.1 Sequential CBM 메인 결과

Sequential 결과가 본 프로젝트의 메인 결과다.

| Metric | Supervised DeiT | DINO ViT | 더 좋은 쪽 | 해석 |
| --- | ---: | ---: | --- | --- |
| Top-1 accuracy | 62.81% | 61.18% | Supervised | 최종 분류 정확도는 supervised가 약간 높다. |
| Concept macro-F1 | 71.28% | 62.81% | Supervised | 사람이 정의한 concept 예측은 supervised가 더 충실하다. |
| Intervention top-1 | 82.65% | 87.94% | DINO | 정답 concept를 넣었을 때 DINO가 더 크게 개선된다. |
| Intervention correction | 65.29% | 76.35% | DINO | DINO가 concept bottleneck에 더 강하게 의존한다. |
| BBox foreground accuracy | 79.97% | 80.57% | DINO | 새 영역 안에 heatmap peak를 두는 능력은 DINO가 아주 약간 높다. |
| Part pointing-game | 23.10% | 17.22% | Supervised | 세밀한 부위 위치 추정은 supervised가 더 좋다. |

### 8.2 전체 결과표

| Backbone | Mode | Top-1 | Concept macro-F1 | Intervention top-1 | Intervention correction | BBox foreground | Part pointing-game |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `deit_base_patch16_224.fb_in1k` | sequential | 0.6281 | 0.7128 | 0.8265 | 0.6529 | 0.7997 | 0.2310 |
| `vit_base_patch16_224.dino` | sequential | 0.6118 | 0.6281 | 0.8794 | 0.7635 | 0.8057 | 0.1722 |
| `deit_base_patch16_224.fb_in1k` | joint | 0.1821 | 0.4184 | 0.0155 | 0.0053 | 0.6978 | 0.1180 |
| `vit_base_patch16_224.dino` | joint | 0.2670 | 0.4159 | 0.0155 | 0.0089 | 0.7859 | 0.1325 |

## 9. 결과 해석

실험 결과는 처음 가설을 완전히 지지하지는 않지만, 의미 있는 부분적인 결론을 준다.

DINO는 bbox foreground accuracy에서 supervised보다 약간 좋았다. 또한 intervention top-1과 intervention correction에서 더 좋은 결과를 보였다. 이는 DINO 기반 CBM이 정답 concept가 주어졌을 때 더 크게 성능이 회복된다는 뜻이며, 모델이 concept bottleneck을 활용할 잠재력이 있다는 해석이 가능하다.

반면 supervised DeiT는 concept macro-F1과 part pointing-game에서 더 좋았다. 즉 사람이 정의한 concept를 직접 맞히는 능력과, 특정 concept를 실제 부위 근처에 위치시키는 세밀한 localization 능력은 supervised가 더 강했다.

따라서 최종 결론은 다음과 같이 정리할 수 있다.

> DINO 사전학습 특징은 coarse foreground localization과 concept intervention 의존성에서 장점을 보였지만, concept prediction fidelity와 fine-grained part localization에서는 supervised DeiT가 더 우수했다. 따라서 자기지도 사전학습이 해석 가능성을 항상 향상시킨다고 보기는 어렵고, 해석 가능성의 종류에 따라 장단점이 다르게 나타난다.

## 10. Joint 학습 결과에 대한 해석

Joint 학습은 기대보다 낮은 결과가 나왔다. supervised joint의 Top-1은 18.21%, DINO joint의 Top-1은 26.70%로 sequential보다 크게 낮았다. 또한 intervention top-1도 1.55%로 매우 낮았다.

이는 joint 학습 자체가 항상 나쁘다는 뜻이라기보다는, 현재 설정에서 loss balance와 학습률, 학습 스케줄이 충분히 튜닝되지 않았기 때문으로 보는 것이 안전하다. concept loss와 classification loss를 동시에 최적화할 때는 두 objective의 scale을 잘 맞춰야 한다. 본 프로젝트에서는 joint를 메인 결과가 아니라 preliminary ablation으로 다루는 것이 적절하다.

## 11. 정성 결과

Concept heatmap을 통해 모델이 특정 개념을 이미지의 어느 위치에서 감지했는지 시각화했다.

Supervised heatmap 예시:

![Supervised heatmap](<C:/Users/USER/Desktop/interpretable-image-classification/outputs/figures/heatmaps/supervised/image_1_heatmaps.png>)

DINO heatmap 예시:

![DINO heatmap](<C:/Users/USER/Desktop/interpretable-image-classification/outputs/figures/heatmaps/dino/image_1_heatmaps.png>)

생성된 전체 heatmap은 다음 위치에 저장되어 있다.

```text
C:\Users\USER\Desktop\interpretable-image-classification\outputs\figures\heatmaps\supervised
C:\Users\USER\Desktop\interpretable-image-classification\outputs\figures\heatmaps\dino
```

## 12. 한계점

본 프로젝트에는 몇 가지 한계가 있다.

첫째, 실험은 한 seed로만 수행되었다. 따라서 작은 차이는 통계적으로 확정적인 결론이라기보다 경향으로 해석해야 한다.

둘째, part pointing-game은 CUB attribute 이름의 prefix를 15개 part에 매핑하는 heuristic을 사용했다. 예를 들어 `has_wing_color`는 wing, `has_bill_shape`는 beak에 대응시키는 방식이다. 이 매핑은 완전히 자동화된 정답이 아니라 설계된 규칙이므로, 일부 attribute에서는 부정확할 수 있다.

셋째, joint 학습은 충분히 튜닝되지 않았다. loss weight, learning rate, epoch 수를 조정하면 결과가 달라질 수 있다.

넷째, 112개 concept 목록은 기존 CBM 프로토콜의 고정 attribute index를 사용했다. 로컬에서 min-count 규칙을 재계산했을 때는 109개가 나왔기 때문에, 재현성을 위해 고정된 CBM-standard 목록을 사용했다.

## 13. 향후 개선 방향

향후 개선 방향은 다음과 같다.

1. 여러 seed로 반복 실험하여 평균과 표준편차를 보고한다.
2. Joint 학습의 loss balance와 learning rate를 튜닝한다.
3. Attention pooling 외에 mean pooling, max pooling, sparse attention pooling을 비교한다.
4. Part mapping 규칙을 더 정교하게 만들거나, attribute별 part mapping table을 수동으로 검증한다.
5. 더 많은 heatmap 예시를 선정하여 정성 분석을 강화한다.
6. Concept intervention을 전체 concept 치환뿐 아니라 top-k concept 치환 방식으로 세분화한다.

## 14. 최종 요약

이 프로젝트는 frozen ViT-B/16 백본 위에 patch-level Concept Bottleneck Model을 얹어 CUB-200-2011 새 분류 문제를 해석 가능하게 만들었다. 모델은 이미지의 patch별로 112개 human concept를 예측하고, 이 concept를 바탕으로 200개 새 종을 분류한다. 또한 concept heatmap을 통해 모델이 어떤 개념을 이미지의 어디에서 보았는지 분석했다.

핵심 비교는 supervised DeiT와 DINO ViT 사이에서 이루어졌다. Sequential CBM 기준으로 supervised는 분류 정확도, concept F1, part localization에서 더 좋았고, DINO는 intervention 성능과 bbox foreground localization에서 더 좋았다. 따라서 DINO가 모든 해석 가능성 지표에서 우수하다는 결론은 아니지만, 특정 해석 지표에서는 자기지도학습 특징의 장점이 확인되었다.
