# Results Summary

Patch-level Concept Bottleneck Model on frozen ViT-B/16 backbones, evaluated on
CUB-200-2011.

## 1. 핵심 결론

Sequential CBM 결과는 발표/보고서의 메인 결과로 쓰기에 충분히 안정적이다.

- Supervised DeiT는 `Top-1`, `Concept F1`, `part pointing-game`에서 더 좋다.
- DINO는 `intervention top-1`, `intervention correction`, `bbox foreground`에서 더 좋다.
- 따라서 "DINO가 항상 더 해석 가능하다"는 결론보다는, "DINO는 foreground 수준의 localization과 concept intervention 의존성에서 장점이 있지만, fine-grained concept fidelity와 part localization은 supervised DeiT가 더 강하다"는 결론이 안전하다.
- Joint 결과는 현재 설정에서는 낮게 나왔으므로 main result가 아니라 preliminary ablation으로 다루는 것이 좋다.

## 2. 실행 환경

| Item | Value |
| --- | --- |
| Dataset | CUB-200-2011 |
| Train / test images | 5,994 / 5,794 |
| Classes | 200 bird species |
| Concepts | 112 CBM-standard CUB attributes |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER |
| PyTorch | `2.11.0+cu128` |
| Input / patch grid | `224 x 224`, `14 x 14` patches |
| Feature dim | 768 |

Verified backbones:

| Role | timm tag | Patch grid | Feature dim |
| --- | --- | ---: | ---: |
| Supervised | `deit_base_patch16_224.fb_in1k` | `14 x 14` | 768 |
| Self-supervised | `vit_base_patch16_224.dino` | `14 x 14` | 768 |

## 3. Main Result: Sequential CBM

Use this table as the primary comparison.

| Metric | Supervised DeiT | DINO ViT | Better | Interpretation |
| --- | ---: | ---: | --- | --- |
| Top-1 accuracy | 62.81% | 61.18% | Supervised | Supervised is slightly better for final classification. |
| Concept macro-F1 | 71.28% | 62.81% | Supervised | Supervised predicts the human concepts more faithfully. |
| Intervention top-1 | 82.65% | 87.94% | DINO | DINO benefits more when predicted concepts are replaced with true concepts. |
| Intervention correction | 65.29% | 76.35% | DINO | DINO has stronger dependence on the concept bottleneck. |
| BBox foreground accuracy | 79.97% | 80.57% | DINO | DINO is slightly better at placing concept peaks inside the bird region. |
| Part pointing-game | 23.10% | 17.22% | Supervised | Supervised is better at fine-grained part-level localization. |

## 4. Full Result Table

| Backbone | Mode | Top-1 | Concept macro-F1 | Intervention top-1 | Intervention correction | BBox foreground | Part pointing-game |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `deit_base_patch16_224.fb_in1k` | sequential | 0.6281 | 0.7128 | 0.8265 | 0.6529 | 0.7997 | 0.2310 |
| `vit_base_patch16_224.dino` | sequential | 0.6118 | 0.6281 | 0.8794 | 0.7635 | 0.8057 | 0.1722 |
| `deit_base_patch16_224.fb_in1k` | joint | 0.1821 | 0.4184 | 0.0155 | 0.0053 | 0.6978 | 0.1180 |
| `vit_base_patch16_224.dino` | joint | 0.2670 | 0.4159 | 0.0155 | 0.0089 | 0.7859 | 0.1325 |

## 5. 보고서용 문장

Short version:

> The main comparison partially supports the hypothesis. DINO features produced
> slightly better foreground localization and stronger test-time intervention
> behavior, but supervised DeiT produced better concept prediction fidelity and
> fine-grained part localization. Thus, self-supervised pretraining did not
> uniformly improve interpretability; its advantage appeared mainly at the
> coarse foreground and intervention level.

Korean version:

> 실험 결과, DINO 사전학습 특징은 bbox 기반 foreground localization과 test-time intervention에서 장점을 보였지만, concept prediction fidelity와 part-level pointing-game에서는 supervised DeiT가 더 우수했다. 따라서 자기지도 사전학습이 해석 가능성을 일관되게 높인다고 보기보다는, coarse localization 및 concept intervention 의존성 측면에서 부분적인 장점을 보인다고 해석하는 것이 타당하다.

Joint ablation note:

> Joint training was included as a preliminary ablation. With the current
> untuned loss balance and training schedule, joint models underperformed the
> sequential CBM. Therefore, the sequential setting should be treated as the main
> result, while the joint setting mainly illustrates the need for careful
> loss-balancing when concept and class objectives are optimized together.

## 6. Qualitative Figures

Supervised heatmap example:

![Supervised heatmap](<C:/Users/USER/Desktop/interpretable-image-classification/outputs/figures/heatmaps/supervised/image_1_heatmaps.png>)

DINO heatmap example:

![DINO heatmap](<C:/Users/USER/Desktop/interpretable-image-classification/outputs/figures/heatmaps/dino/image_1_heatmaps.png>)

All generated heatmaps:

```text
C:\Users\USER\Desktop\interpretable-image-classification\outputs\figures\heatmaps\supervised
C:\Users\USER\Desktop\interpretable-image-classification\outputs\figures\heatmaps\dino
```

## 7. Notes and Caveats

- The sequential results are the main results.
- Joint training was not tuned; it should be described as a preliminary ablation.
- Part pointing-game uses a heuristic mapping from CUB attribute prefixes to the 15 annotated CUB parts.
- Results are from one seed, so the report should avoid overclaiming small differences.
- The data module uses the 112 standard CBM attribute indices. The local recomputation of the min-count rule produced 109 attributes, so the fixed CBM-standard list is used for reproducibility.
