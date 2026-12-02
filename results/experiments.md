# Experiment notes

The values below summarize the experiments recorded during development.
They are not all directly comparable: architectures, epoch counts and training
setups differed between runs.

| Experiment | Validation accuracy | Notes |
|---|---:|---|
| Initial CNN, no augmentation | ~54% | Early baseline |
| Random crop + horizontal flip | ~60.54% | 20 epochs |
| Label smoothing + weight decay | ~67.56% | 30 epochs |
| Wide CNN | ~73.40% | 60 epochs |
| Wide2 CNN | ~74.74% | 60 epochs |
| Wide3 CNN | ~75.46% | 60 epochs |
| Wide3 + multi-view TTA | ~76.86% | Validation |
| Custom ResNet, 120 epochs | 79.12% | Best validation checkpoint |
| Custom ResNet with EMA | 79.16% | Difference from non-EMA run was very small |

## Final competition result

- Final model: `MyResNet`
- Final training: 120 epochs on all 50,000 labeled training images
- Optimizer: AdamW
- Maximum learning rate: `3e-3`
- Scheduler: OneCycleLR
- Label smoothing: `0.1`
- Weight decay: `5e-4`
- CutMix probability: `0.5`
- TTA: five shifts, each with original and horizontally flipped view
- Best reported Public Leaderboard score: **80.60%** (`submission_v16.csv`)
- Best reported Private Leaderboard score: **81.60%** (`submission_v16.csv`)

The final full-data training run did not use a validation set for checkpoint
selection. It saved the weights from the last epoch. Public leaderboard score
and validation accuracy are different measurements and should not be conflated.
