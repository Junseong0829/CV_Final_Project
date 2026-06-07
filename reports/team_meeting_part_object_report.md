# Part-Object 중심 Concept Bottleneck 개선 보고서

팀플 회의 공유용 요약

작성일: 2026-06-07  
프로젝트: Interpretable Image Classification on CUB-200-2011

## 1. 한 줄 요약

기존 모델은 112개 concept으로 새를 분류했지만, 부리, 눈, 날개 같은 part-object 위치 설명은 약했다. 오늘 작업에서는 concept 수를 64개로 줄이고, part-object 중심 concept만 남긴 뒤, 모델이 예측에 사용한 concept별 heatmap이 실제 부위와 얼마나 맞는지까지 검증했다.

핵심 결과는 다음과 같다.

| 모델 | 분류 정확도 Top-1 | Top reason concept의 part hit rate | 설명 특성 |
| --- | ---: | ---: | --- |
| 기존 112 concept | 0.6281 | 0.4361 | 분류는 더 강하지만, size/color/shape처럼 위치가 애매한 concept이 많이 섞임 |
| 개선 64 concept | 0.5721 | 0.5012 | 분류 정확도는 낮아졌지만, 예측 이유가 part-object 중심으로 바뀜 |

## 2. 기존 방식의 문제

기존 모델은 CUB attribute 중 112개 concept을 사용했다. 예를 들면 다음과 같은 concept들이 있다.

- `has_bill_shape::dagger`
- `has_eye_color::black`
- `has_wing_pattern::solid`
- `has_primary_color::white`
- `has_size::medium`
- `has_shape::duck-like`

여기서 문제는 모든 concept이 특정 부위에 대응되는 것은 아니라는 점이다. `has_bill...`은 부리 위치와 연결할 수 있지만, `has_primary_color`, `has_size`, `has_shape`는 이미지의 어느 한 part와 직접 연결하기 어렵다.

따라서 기존 112개 concept 모델은 분류 설명으로는 어느 정도 의미가 있지만, "모델이 부리를 봤는가?", "날개를 봤는가?", "눈을 봤는가?"처럼 part-object 단위로 해석하기에는 부족했다.

## 3. 변경 1: raw heatmap 대신 attended heatmap 사용

기존 heatmap은 각 patch가 특정 concept처럼 보이는 확률만 사용했다.

```text
raw heatmap = patch_concept_prob
```

하지만 이것만 보면 색이나 질감이 비슷한 배경, 몸통, 다른 부위까지 같이 켜질 수 있다. 그래서 attention을 같이 반영했다.

```text
attended_prob = patch_concept_prob * attention_weight
```

의미는 다음과 같다.

```text
이 patch가 concept처럼 보이는가?
그리고 모델이 이 patch를 중요하게 봤는가?
```

이렇게 바꾸자 같은 112개 모델에서도 part localization이 개선되었다.

| 모델 | Heatmap 방식 | Part pointing | BBox foreground |
| --- | --- | ---: | ---: |
| 112 concept | raw prob | 0.2310 | 0.7997 |
| 112 concept | attended prob | 0.3812 | 0.9360 |

![Part-object localization summary](<C:/Users/USER/Desktop/interpretable-image-classification/outputs/figures/part_object_localization_summary.png>)

## 4. 변경 2: concept을 112개에서 64개로 축소

기존 112개 concept 중에서 part-object와 더 잘 연결되는 concept을 우선 선택했다. 선택 기준은 다음과 같다.

1. CUB part annotation과 연결 가능한 concept인지 확인했다.
2. train split에서 concept heatmap peak가 실제 part 위치 근처에 찍히는지 계산했다.
3. 부리, 머리, 날개, 몸통, 꼬리, 다리 그룹별로 균형을 맞추면서 총 64개 concept을 선택했다.

64개 subset의 효과는 다음과 같다.

| 모델 | Heatmap 방식 | Part pointing | BBox foreground | Concept F1 |
| --- | --- | ---: | ---: | ---: |
| 112 concept | raw prob | 0.2310 | 0.7997 | 0.7128 |
| 112 concept | attended prob | 0.3812 | 0.9360 | 0.7128 |
| 64 concept | raw prob | 0.2910 | 0.8609 | 0.7321 |
| 64 concept | attended prob | 0.4862 | 0.9841 | 0.7321 |

분류 정확도는 낮아졌다.

```text
112 concept Top-1 = 0.6281
64 concept Top-1  = 0.5721
```

하지만 part-object 설명력은 높아졌다.

```text
112 attended part pointing = 0.3812
64 attended part pointing  = 0.4862
```

즉, 이번 개선은 "분류 성능만 최대화"가 아니라 "사람이 이해 가능한 part-object 설명을 더 잘 만드는 방향"이다.

## 5. 변경 3: concept별로 빛나는 영역을 다르게 표시

기존에는 이미지에서 점수가 높은 concept 몇 개를 자동으로 보여줬다. 그러면 몸통, 배경, 날개, 부리 등 여러 부위가 섞여 보였다.

오늘은 concept 선택에 따라 heatmap이 바뀌도록 만들었다.

```text
has_bill... 선택 -> 부리 영역 glow
has_eye... 선택  -> 눈 영역 glow
has_wing... 선택 -> 날개 영역 glow
```

예시는 다음과 같다.

![Beak glow](<C:/Users/USER/Desktop/interpretable-image-classification/outputs/figures/heatmaps/supervised_part64_beak_glow/image_1_heatmaps.png>)

![Eye and beak glow](<C:/Users/USER/Desktop/interpretable-image-classification/outputs/figures/eye_beak_glow_part_annotation/image_239_eye_beak_glow.png>)

![Wing glow](<C:/Users/USER/Desktop/interpretable-image-classification/outputs/figures/wing_glow_gt_guided/image_126_wing_glow.png>)

중요한 구분은 다음과 같다.

| 시각화 방식 | 의미 | 보고서/발표에서의 용도 |
| --- | --- | --- |
| model-only | 모델 heatmap만 사용 | 가장 정직한 모델 설명 |
| GT-guided | 모델 heatmap에 CUB part 위치를 soft mask로 가이드 | 모델 설명과 시각적 명확성의 절충 |
| annotation-only | CUB part annotation 자체를 glow로 표시 | 발표용 예시, 모델 설명으로는 사용하면 안 됨 |

## 6. 변경 4: 예측 이유 concept을 자동으로 뽑고 검증

가장 중요한 새 기능은 "모델이 예측한 이유"를 concept 단위로 분해한 것이다.

모델은 concept score를 받아 최종 class를 예측한다.

```text
concept scores -> linear classifier -> predicted class
```

어떤 이미지에 대해 모델이 특정 클래스를 예측하면, 각 concept이 그 예측에 얼마나 기여했는지 계산했다.

```text
concept contribution = concept probability * classifier weight for predicted class
```

예를 들어 모델이 어떤 새를 `Laysan Albatross`라고 예측했다면, 다음과 같은 방식으로 top reason concept을 뽑는다.

```text
has_bill_shape::hooked_seabird
has_forehead_color::white
has_crown_color::white
has_back_pattern::solid
...
```

그리고 각 concept마다 별도의 heatmap을 그려, 그 concept이 실제로 해당 부위에서 켜지는지 확인했다.

![Prediction concept explanation](<C:/Users/USER/Desktop/interpretable-image-classification/outputs/figures/prediction_concepts_112_model_only/image_61_prediction_concepts.png>)

각 패널의 표시 의미는 다음과 같다.

```text
contrib = 이 concept이 예측에 기여한 정도
p       = 이 이미지에서 해당 concept이 있다고 본 확률
w       = 예측 클래스가 이 concept을 중요하게 쓰는 정도
hit     = heatmap peak가 실제 part 위치 근처에 있음
miss    = heatmap peak가 실제 part 위치와 어긋남
```

## 7. 검증 결과

전체 test split에 대해, 예측 이유 top-5 concept이 실제 part 위치와 맞는지 검증했다.

| 모델 | Top reason 총 개수 | Part 매핑 가능 비율 | 실제 visible part 있음 | Part hit rate | Weighted hit rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| 112 concept | 28,970 | 90.3% | 80.5% | 43.6% | 44.9% |
| 64 concept | 28,956 | 100.0% | 91.7% | 50.1% | 51.3% |

64개 모델은 top reason concept이 전부 part에 매핑된다. 즉, 설명이 더 구체적인 부위 중심으로 바뀌었다.

부위별 hit rate는 다음과 같다.

| 부위 | 112 concept | 64 concept | 해석 |
| --- | ---: | ---: | --- |
| 부리 | 40.5% | 62.6% | 가장 크게 개선됨 |
| 머리/눈/목/이마 | 57.6% | 56.3% | 기존도 비교적 좋았고 유지됨 |
| 날개 | 46.5% | 51.0% | 완만하게 개선됨 |
| 몸통 | 45.2% | 49.7% | 소폭 개선됨 |
| 다리 | 10.1% | 17.9% | 아직 낮음 |
| 꼬리 | 4.1% | 4.7% | 거의 개선 안 됨 |

결론적으로, 부리와 날개 중심 설명은 좋아졌지만, 꼬리와 다리는 아직 어렵다.

## 8. 왜 꼬리와 다리는 어려운가

현재 backbone은 ViT-B/16이다. 입력 이미지는 224 x 224이고 patch size는 16이다.

```text
224 / 16 = 14
14 x 14 = 196 patches
```

즉, 모델이 보는 위치 단위는 14 x 14 격자다. 부리, 눈, 다리, 꼬리처럼 작은 부위는 몇 개 patch에만 걸리기 때문에 정확한 localization이 어렵다.

업스케일과 blur는 시각화를 보기 좋게 만들 수는 있지만, 모델이 원래 보지 못한 세밀한 위치 정보를 새로 만들지는 못한다.

```text
upsampling = 보기 좋게 보간
not new evidence = 새로운 모델 정보는 아님
```

따라서 진짜 위치 성능을 더 올리려면 다음 중 하나가 필요하다.

- ViT/8처럼 patch size가 더 작은 backbone 사용
- 입력 해상도를 224보다 크게 올려 feature 재추출
- CUB part annotation을 loss로 넣어 part-supervised training
- segmentation mask 또는 SAM 기반 pseudo-mask를 활용

## 9. 오늘 추가한 코드

| 파일 | 역할 |
| --- | --- |
| `scripts/build_part_object_subset.py` | 112개 concept 중 part-object 중심 64개 subset 생성 |
| `scripts/render_part_glow.py` | 부리, 눈, 날개, 꼬리 등 target별 glow 생성 |
| `scripts/render_eye_beak_glow.py` | 눈 + 부리 복합 glow 생성 |
| `scripts/render_prediction_concepts.py` | 예측 클래스에 기여한 top concept별 heatmap 생성 |
| `scripts/evaluate_prediction_concepts.py` | top reason concept의 part localization hit rate 검증 |
| `src/eval/localization.py` | raw/attention/attended heatmap 평가 지원 |
| `src/viz/heatmaps.py` | concept filtering, glow, part overlay 옵션 추가 |
| `src/train/sequential.py` | concept subset metadata를 checkpoint에 저장 |

## 10. 팀 회의에서 말할 핵심 멘트

이번 개선의 핵심은 분류 정확도를 무조건 올리는 것이 아니라, 모델이 왜 그렇게 예측했는지 사람이 이해할 수 있게 만드는 것이다.

기존 112개 concept은 분류 정확도는 더 높았지만, 설명에 `primary color`, `size`, `shape`처럼 위치가 애매한 concept이 많이 섞였다. 그래서 부리, 눈, 날개 같은 part-object와 직접 연결되는 concept 중심으로 64개 subset을 만들었다.

그 결과 Top-1 accuracy는 0.628에서 0.572로 내려갔지만, 예측 이유 top concept이 실제 부위와 맞는 비율은 43.6%에서 50.1%로 올라갔다. 특히 부리는 40.5%에서 62.6%로 크게 개선되었다.

또한 단순 patch probability 대신 attention까지 반영한 attended heatmap을 사용해, "concept처럼 보이는 곳"이 아니라 "모델이 실제 예측에서 중요하게 본 concept 위치"를 시각화했다.

현재 한계는 ViT-B/16의 14 x 14 patch 해상도다. 따라서 눈, 부리, 다리, 꼬리처럼 작은 부위는 시각적으로 부드럽게 보이게 할 수는 있지만, 실제 위치 정보는 여전히 coarse하다. 다음 단계는 ViT/8, 고해상도 feature, 또는 part-supervised loss를 적용하는 것이다.

## 11. 최종 판단

오늘 작업은 성공적으로 part-object 중심 설명 가능성을 높였다.

다만 최종 모델 선택은 목적에 따라 달라진다.

| 목적 | 추천 모델 |
| --- | --- |
| 분류 정확도 우선 | 기존 112 concept supervised model |
| part-object 설명 우선 | 64 concept part-focused model |
| 발표용 시각화 | GT-guided 또는 annotation-only glow |
| 정직한 모델 설명 | model-only prediction concept heatmap |

따라서 보고서에서는 "64 concept 모델은 분류 정확도를 일부 희생했지만, 예측 이유 concept이 실제 부위와 정렬되는 정도를 개선했다"라고 설명하는 것이 가장 적절하다.

