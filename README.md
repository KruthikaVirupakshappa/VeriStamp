# VeriStamp

VeriStamp detects whether an image is real or AI-generated and stores the detector verdict inside the image as an invisible watermark.

## Project Overview

The project has three main parts:

- M1 detects generator traces using image noise and frequency features.
- M2 detects semantic image patterns using frozen CLIP features.
- M3 stores and reads the detector verdict inside the image.

Late Fusion combines the M1 and M2 predictions.

The pipeline assigns one of three verdicts: Real, Uncertain, or AI. M3 stores the verdict, probability information, detector information, image information, and a checksum inside the image.

## Dataset and Evaluation

The detectors use GenImage with a three-fold leave-one-generator-out evaluation. The generators are Stable Diffusion v1.4, ADM, and VQDM. Each fold holds out one generator as the unseen generator.

| Split | Images |
|---|---:|
| Train | 1,400 |
| Validation | 300 |
| Test seen | 300 |
| Test unseen | 1,000 |

The same split files are used for M1, M2, and Fusion. The preprocessing uses matched image formats and avoids unnecessary resizing to reduce shortcut learning.

## M1

M1 uses a ResNet-50 with high-pass residual and FFT frequency features. It uses native image crops, equal JPEG preprocessing, and leave-one-generator-out evaluation.

| Model | Mean unseen-generator AUROC |
|---|---:|
| RGB baseline | 0.794 |
| M1 frequency and noise | 0.822 |

Initial experiments showed that resizing created a shortcut. The final evaluation used native crops and matched preprocessing for real and AI images.

## M2

M2 uses frozen CLIP ViT-B/16 features followed by a small MLP classifier.

| Held-out generator | Clean | JPEG65 | JPEG30 |
|---|---:|---:|---:|
| Stable Diffusion v1.4 | 0.906 | 0.822 | 0.674 |
| ADM | 0.952 | 0.886 | 0.792 |
| VQDM | 0.945 | 0.906 | 0.802 |
| Baseline mean | 0.936 | 0.871 | 0.756 |

The stamp-augmented M2 run reached a mean clean unseen-generator AUROC of 0.929. Stamp augmentation slightly reduced clean AUROC, but it reduced the effect of the watermark on M2 scores.

## Fusion

Early Fusion concatenates the M1 and M2 feature vectors and trains an additional MLP. Its training AUROC was close to 1.0, while its mean unseen-generator AUROC was 0.840. This indicated overfitting to seen generators.

Late Fusion averages the detector probabilities:

```text
P(AI) = (P_M1(AI) + P_M2(AI)) / 2
```

| Fusion method | Mean unseen-generator AUROC |
|---|---:|
| Early Fusion | 0.840 |
| Late Fusion baseline | 0.925 |
| Late Fusion updated | 0.919 |

For JPEG30, Early Fusion reached a mean AUROC of 0.743 and Late Fusion reached 0.776. Late Fusion was selected for the main VeriStamp pipeline because it generalised better and did not require additional training.

## RQ3: Effect of the Stamp on Detector Scores

RQ3 scored 300 real images and 300 AI images before and after stamping.

| Detector | Real score change | Verdicts changed | AUROC before / after |
|---|---:|---:|---:|
| M1 | +0.0043 | 53 / 600 | 0.7535 / 0.7404 |
| M2 baseline | +0.0645 | 127 / 600 | 0.9339 / 0.9222 |
| M2 stamp-augmented | +0.0225 | 103 / 600 | 0.9173 / 0.9094 |
| Late Fusion baseline | +0.0344 | 82 / 600 | 0.9030 / 0.8937 |
| Late Fusion updated | +0.0134 | 79 / 600 | 0.8880 / 0.8777 |

The stamp had little effect on M1 because M1 focuses on high-pass and frequency information. M2 was more affected because CLIP responds to visual and semantic changes. Stamp-augmented training reduced the M2 score shift from +0.0645 to +0.0225. The updated Late Fusion run reduced its shift from +0.0344 to +0.0134.

## M3 Watermark Evaluation

| Edit | Valid stamp rate |
|---|---:|
| PNG | 96.0% |
| Screenshot | 94.2% |
| JPEG quality 70 | 90.0% |
| JPEG quality 50 | 72.4% |
| Inpainting 10% | 92.0% |
| Inpainting 25% | 50.5% |
| Inpainting 50% | 2.5% |
| Stable Diffusion VAE round trip | 13.6% |

The stamp usually survives normal editing. Regeneration and large inpainting areas can destroy it.

## Repository Structure

```text
configs/
data/splits/
models/
preprocessing/
training/
experiments/
m3_experiments/
```

Important files include:

```text
training/train_detector.py
training/train_fusion.py
training/evaluate_fusion_jpeg.py
models/m2_clip.py
models/fusion.py
models/thresholds.py
configs/m2.yaml
configs/fusion.yaml
```

## Running M2

```bash
.venv/bin/python -m training.train_detector \
  --config configs/m2.yaml \
  --fold-spec data/splits/m2_m1_aligned_n500_seed42/folds.json \
  --fold all \
  --run-dir experiments/m2_run \
  --workers 0
```

M2 outputs are saved under the selected `--run-dir`. They include embeddings, checkpoints, validation results, test results, and AUROC summaries.

## Running Fusion

```bash
.venv/bin/python -m training.train_fusion \
  --config configs/fusion.yaml \
  --m1-feature-dir <M1_FEATURE_DIR> \
  --m2-embedding-dir <M2_EMBEDDING_DIR> \
  --m2-prediction-dir <M2_PREDICTION_DIR> \
  --run-dir experiments/fusion_run \
  --workers 0
```

Replace the paths in angle brackets with the local M1 and M2 artifact paths. Fusion outputs include Early Fusion, Late Fusion, thresholds, three-way verdict results, unseen-generator metrics, and JPEG results.

## Reproducibility

To reproduce the experiments, use the repository code, matching configuration files, saved split files, M1 feature files, M2 checkpoints, M2 embeddings, M2 predictions, M3 checkpoints, and image manifests.

Large datasets, checkpoints, embeddings, and experiment caches are kept outside GitHub when they are too large. Their download locations are provided in the project Drive folders.

## Main Conclusions

M1 frequency and noise features improved over the RGB baseline. M2 CLIP features gave the strongest clean unseen-generator result. Late Fusion generalised better than Early Fusion and avoided the overfitting seen when feature vectors were concatenated and trained together.

The watermark survived common edits such as screenshots and moderate JPEG compression. Regeneration and large inpainting areas were more difficult. The stamp affected M2 more than M1. Stamp-augmented training reduced this effect, with a small decrease in clean AUROC.

The final system uses Late Fusion and a three-way Real, Uncertain, and AI decision.
