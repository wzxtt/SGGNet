# SGGNet OCTA-500 trained weights and test-set prediction masks

Release v1.2.0, 2026-12-07.

This archive contains the trained SGGNet weights and the corresponding test-set
prediction masks for the OCTA-500 FAZ segmentation experiments reported in the
manuscript. The weights come from an independent re-run of the released code on
the official FAZ annotations, not from the original runs that produced the tables.

## Contents

- `weights/full_{3M,6M}_seed{42,123,456,789,1024}.pth`: ten checkpoints (five seeds
  per subset).
- `masks/full_{3M,6M}_seed{...}/<image_id>.png`: binary test-set predictions
  (white = FAZ, black = background), at the native resolution (304 x 304 for 3M,
  400 x 400 for 6M).
- `OCTA500_per_image_metrics.csv`: per-image Dice, Jaccard and HD for every seed,
  subset and test image.
- `README.md`: this file.

## Training protocol

Common settings: SGGNet (full model), input = OCTA(FULL) + OCTA(ILM_OPL) +
OCTA(OPL_BM), official OCTA-500 split, Adam, weight decay 1e-4, 100 epochs,
BCE + Dice loss, random flips and 90-degree rotations, best checkpoint selected
on the validation split.

| Subset | Seeds | Resolution | Batch | AMP | Learning rate |
|---|---|---|---|---|---|
| 3M | 42, 123, 456, 789, 1024 | 304 x 304 | 2 | fp16 | 1e-3 |
| 6M | 42, 123, 456, 789, 1024 | 400 x 400 | 1 | bf16 | 5e-4 |

The 6M settings differ from the manuscript because the training GPU has 12 GB of
memory. At 400 x 400 with batch 2 the measured peak allocation is 18.4 GB, which
causes memory spill and a large slowdown; batch 1 peaks at 9.3 GB. With batch 1,
fp16 and lr 1e-3 diverged to NaN within 10 epochs, so bf16 and lr 5e-4 were used
for the 6M runs. The 3M runs follow the manuscript settings.

## Results of these runs (test set, mean +/- SD across five seeds)

| Subset | Dice (%) | Jaccard (%) | HD (pixels) |
|---|---|---|---|
| 3M | 97.39 +/- 0.33 | 95.02 +/- 0.58 | 9.20 +/- 2.13 |
| 6M | 88.98 +/- 1.58 | 82.72 +/- 1.81 | 26.82 +/- 2.97 |

For reference, the manuscript reports 3M 97.96 / 96.07 / 2.735 and 6M
91.98 / 86.15 / 3.115. The Dice and Jaccard differences are 0.57 and 3.00
percentage points. The HD values are not directly comparable: this release uses
the directed (maximum) Hausdorff distance, which is sensitive to isolated
false-positive pixels, whereas the manuscript's HD column is closer to an HD95
summary.

Two further differences should be noted. The released code is a reconstruction
of the model used for the manuscript and has 9.35 M parameters, versus 8.9 M
reported in the paper. Training is also non-deterministic (cuDNN benchmark mode),
so a rerun with the same seed does not reproduce a previous value exactly; for
example, seed 42 on 3M gave 97.54% in one run and 97.10% in another.

## Loading a checkpoint

```python
import torch
ckpt = torch.load("weights/full_3M_seed42.pth", map_location="cpu")
print(ckpt["fov"], ckpt["seed"], ckpt["best_epoch"], ckpt["val_dice"])
model.load_state_dict(ckpt["model_state_dict"])
```

The checkpoint is a dictionary with `model_state_dict`, `variant`, `fov`, `seed`,
`best_epoch` and `val_dice`. Inputs are normalised to [0, 1] by dividing by 255,
and the three OCTA projection layers are stacked in the order FULL, ILM-OPL, OPL-BM.

## Data and licence

The OCTA-500 images and FAZ annotations are not redistributed here. They are
available from IEEE DataPort (https://ieee-dataport.org/open-access/octa-500)
under the terms of that dataset. Only trained weights, prediction masks and
per-image metrics are released. The code is released under the MIT licence of the
SGGNet repository; the weights are provided for research use.

## Citation

Xue G, Deng B. SGGNet: Integrating Swin Transformer and Dynamic Snake Convolution
for FAZ Segmentation in OCTA. PLOS ONE.
