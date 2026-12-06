# OCTA-500 ablation reproduction (component variants)

This folder contains the code used to re-run the component ablation in Table 4 of the
manuscript on the official OCTA-500 FAZ labels.

## Inputs

The model takes the three OCTA projection maps (`OCTA(FULL)`, `OCTA(ILM_OPL)`,
`OCTA(OPL_BM)`) distributed in `Projection Maps` of the OCTA-500 archive, at native
resolution (304 x 304 for 3M, 400 x 400 for 6M). Masks are the official FAZ annotations.

## Variant switches

`model/sggnet.py` and `model/swin_snake_dual.py` expose the component toggles used for
the one-factor-at-a-time ablation:

| Variant | Flags |
|---|---|
| Baseline | `use_dscg=False, use_grfb=False, use_v2=False, revised_norm=False, use_avgpool=False` |
| + Avg Pooling | `use_avgpool=True` |
| + SwinT V2 | `use_v2=True` |
| + Revised Norm | `use_v2=True, revised_norm=True` |
| + GRFB | `use_grfb=True` |
| + DSCG | `use_dscg=True` |
| SGGNet (Full) | all five enabled |

With all flags at their defaults the model is identical to the released architecture, so
existing inference scripts are unaffected.

## Training

`train_ablation.py` follows the manuscript protocol: Adam, lr 1e-3, weight decay 1e-4,
batch size 2, 100 epochs, BCE + Dice loss, flips and 90-degree rotations, best checkpoint
selected on the validation split. Usage:

```bash
python reproduce/octa500/train_ablation.py --variant full --fov 3M --seed 42 --epochs 100
```

## Re-run output

`rerun_3M_full_seed42_per_image.csv` is the per-image output of an early single-seed
re-run. The final five-seed re-runs for both subsets, together with the trained
weights and test-set masks, are described in `OCTA500_weights_README.md` and in
release v1.2.0. Across five seeds the test Dice is 97.39 +/- 0.33% (3M) and
88.98 +/- 1.58% (6M), and Jaccard 95.02 +/- 0.58% and 82.72 +/- 1.81%. The HD in
these scripts is the directed (maximum) Hausdorff distance, which is more sensitive
to isolated false-positive pixels than the HD95 summary and is therefore not
directly comparable to the HD column of Table 4.
