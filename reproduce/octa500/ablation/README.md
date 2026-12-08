# Ablation per-seed and per-image outputs (release v1.3.0)

Per-seed and per-image Dice, Jaccard and HD for the seven ablation rows in Table 4
of the manuscript: baseline, +Avg Pooling, +SwinT V2, +Revised Norm, +GRFB, +DSCG
and SGGNet (Full).

## Important: what these files are

These are **independent re-runs of the released implementation**, not the original
runs behind Table 4. The original per-seed and per-image outputs were not retained.
The component switches in `model/sggnet.py` and `model/swin_snake_dual.py` are a
reconstruction of the modules described in Section 3, so the values here differ
from the published Table 4 and should not be used to recompute it.

The data are released for transparency, so that the behaviour of the released code
can be inspected directly.

## Protocol

| Subset | Seeds | Resolution | Batch | AMP | Learning rate | Epochs |
|---|---|---|---|---|---|---|
| 3M | 42, 123, 456 | 304 x 304 | 2 | fp16 | 1e-3 | 100 |
| 6M | 42, 123, 456 | 400 x 400 | 1 | bf16 | 5e-4 | 100 |

Input: OCTA(FULL) + OCTA(ILM_OPL) + OCTA(OPL_BM). Official OCTA-500 split and FAZ
labels. Adam, weight decay 1e-4, BCE + Dice, flips and 90-degree rotations, best
checkpoint on the validation split. The 6M settings were reduced to batch 1, bf16
and lr 5e-4 because batch 2 at 400 x 400 requires 18.4 GB and the training GPU has
12 GB.

## Files

- `ablation_per_seed.csv`: 42 rows (7 variants x 3 seeds x 2 subsets), with the
  mean Dice, Jaccard and HD of each run.
- `per_image/per_image_{variant}_{fov}_seed{seed}.csv`: per-image metrics for the
  50 (3M) or 100 (6M) test images of each run.

HD is the directed (maximum) Hausdorff distance in pixels, as computed by
`reproduce/octa500/train_ablation.py`.

## Aggregate results of these runs (mean +/- SD across three seeds)

| Variant | 3M Dice | 3M Jaccard | 6M Dice | 6M Jaccard |
|---|---|---|---|---|
| Baseline | 97.73 +/- 0.12 | 95.64 +/- 0.22 | 85.30 +/- 1.74 | 78.83 +/- 2.08 |
| + Avg Pooling | 97.61 +/- 0.19 | 95.40 +/- 0.35 | 86.81 +/- 1.63 | 80.56 +/- 1.75 |
| + SwinT V2 | 97.61 +/- 0.19 | 95.41 +/- 0.36 | 83.65 +/- 2.41 | 77.01 +/- 2.27 |
| + Revised Norm | 97.76 +/- 0.07 | 95.68 +/- 0.14 | 83.69 +/- 2.07 | 77.16 +/- 2.52 |
| + GRFB | 97.83 +/- 0.16 | 95.80 +/- 0.31 | 87.05 +/- 2.98 | 80.68 +/- 2.96 |
| + DSCG | 96.07 +/- 0.25 | 92.63 +/- 0.42 | 88.74 +/- 0.19 | 81.74 +/- 0.28 |
| SGGNet (Full) | 97.21 +/- 0.29 | 94.69 +/- 0.52 | 88.66 +/- 1.92 | 82.26 +/- 2.22 |

## Data and licence

OCTA-500 images and annotations are not redistributed. The code is under the MIT
licence of the repository; these CSV files are released under the same terms.
