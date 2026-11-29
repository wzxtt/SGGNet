# OCTAGON external validation

This directory contains the code and results for the external validation on the
OCTAGON dataset (de Moura Ramos et al., Zenodo, DOI 10.5281/zenodo.24341401),
which is licensed CC BY-NC 4.0.

## Protocol

- 213 OCTA images with manual FAZ annotations (144 healthy, 69 diabetic; 3x3 mm
  and 6x6 mm fields; 320x320 pixels).
- Each image contains a single plexus, so the grayscale image is repeated across
  the three input channels and resized to 160x160.
- Stratified split by class and field of view: 150 training, 21 validation and
  42 test images (`results/octagon_split.csv`).
- SGGNet and a U-Net baseline: Adam, learning rate 5e-4, weight decay 1e-4,
  batch 1 (SGGNet) or 4 (U-Net), 30 epochs, BCE + Dice loss, random flips and
  90-degree rotations.
- Test time: threshold selected on the validation set; predictions averaged over
  eight flip/rotation views and five seeds for both models.

## Results (test set, n = 42)

| Model | Dice | Jaccard | HD (px) |
|-------|------|---------|---------|
| U-Net | 0.807 | 0.718 | 19.00 |
| SGGNet | 0.823 | 0.735 | 5.65 |

Paired differences were not significant (Dice p = 0.46, Jaccard p = 0.40,
HD p = 0.15).

## Files

- `train_octagon.py`: training script for both models.
- `eval_octagon.py`: threshold selection and test-time augmentation/ensembling.
- `save_masks.py`: writes the released test-set prediction masks.
- `results/`: split, per-seed and per-image metrics, ensemble metrics, summary.
- Weights and prediction masks are attached to the GitHub release `v1.1.0`.

## Notes

The OCTAGON images are not redistributed here. Only our derived results,
weights and predictions are released. Code is MIT; derived artifacts are
CC BY 4.0.
