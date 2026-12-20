# OD_Image_Adapt_DANN

**Phase 2 item `SimToReal_Adaptation` - S-verification (works + converges on simple data) on FashionLetters36 -> FL36-C**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| SimToReal_Adaptation | M01 perception.detection | supervised (source) + adversarial domain alignment (unlabelled target) | from_scratch | pass | 0.197 mean over 4 seeds (range 0.099 - 0.329) |

## Method

DANN: gradient-reversal domain classifier on the ResNet layer4 features; labelled source = FL36, unlabelled target = FL36-C, 30 epochs. Evaluation of the target with BN statistics re-estimated on the unlabelled target images (v1 used source statistics and scored 0.000).

Paper: Ganin & Lempitsky, Unsupervised Domain Adaptation by Backpropagation, ICML 2015 (arXiv:1409.7495); AdaBN: Li et al. (arXiv:1603.04779)

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| p2x_dann_v2 | 777 | pass | mAP50_FL36C | 0.099 | 7.851 -> 0.907 | 1.35 | map50_fl36_clean=0.563, map50_fl36c_source_bn=0.000, map50_fl36c_target_bn=0.099, peak_vram_gb=1.150, params=14434489 |
| p2x_dann_v2_s778 | 778 | pass | mAP50_FL36C | 0.123 | 7.903 -> 0.920 | 1.36 | map50_fl36_clean=0.543, map50_fl36c_source_bn=0.000, map50_fl36c_target_bn=0.123, peak_vram_gb=1.150, params=14434489 |
| p2x_dann_v2_s779 | 779 | pass | mAP50_FL36C | 0.329 | 7.513 -> 0.885 | 1.36 | map50_fl36_clean=0.615, map50_fl36c_source_bn=0.000, map50_fl36c_target_bn=0.329, peak_vram_gb=1.150, params=14434489 |
| p2x_dann_v2_s780 | 780 | pass | mAP50_FL36C | 0.238 | 7.378 -> 0.928 | 1.36 | map50_fl36_clean=0.565, map50_fl36c_source_bn=0.000, map50_fl36c_target_bn=0.238, peak_vram_gb=1.150, params=14434489 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| p2x_dann_v2_model.pth | p2x_dann_v2 | `b174a0e9658761a8729e1fabca2f15d7137a0f6b1e84a603485dbf4d1e14d79d` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python p2_extra.py --method dann --name p2x_dann_v2 --epochs 30 --lr 0.0001
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
