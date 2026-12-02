# CIFAR-100 Image Classification with PyTorch

A hands-on image-classification project built around a custom ResNet-style CNN.
The project documents architecture experiments, regularization, data augmentation,
and test-time augmentation (TTA) on CIFAR-100.

## Result

- **Best reported Kaggle Public Leaderboard score: 80.60%**
- Submission: `submission_v16.csv`
- Final checkpoint: `best_model_ResNet_full.pt`
- Inference: 5 spatial shifts, each evaluated with and without horizontal flip
  (10 views in total).

The score above is the Public Leaderboard result, not a claim about the private
leaderboard score.

## Model

The final network is a custom ResNet-style CNN implemented from basic PyTorch
layers. It is not an exact ResNet-18 implementation.

- 3x3 convolutional stem
- Six residual blocks
- Projection shortcuts when channel count or spatial resolution changes
- Batch Normalization and ReLU
- Global Average Pooling
- Linear classifier with 100 outputs

Input: `(batch, 3, 32, 32)`  
Output: `(batch, 100)` logits

## Experiments

The original experiments explored:

- Increasing CNN width
- Random crop and random horizontal flip
- CutMix
- Label smoothing
- AdamW weight decay
- OneCycleLR
- Exponential Moving Average (EMA)
- Test-Time Augmentation (TTA)

See [`results/experiments.md`](results/experiments.md) for a compact summary.

## Repository layout

```text
cifar100-resnet-pytorch/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── cifar100_project.ipynb
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── train.py
├── results/
│   └── experiments.md
├── data/
│   └── README.md
└── checkpoints/
    └── README.md
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Data

Place the competition files in the `data/` directory:

```text
data/
├── cifar100-train.npz
└── cifar100-test.npz
```

The expected arrays are:

- `training_images`: `(50000, 32, 32, 3)`, RGB `uint8`
- `training_labels`: `(50000,)`, class IDs from 0 to 99
- `testing_images`: `(10000, 32, 32, 3)`, RGB `uint8`

The dataset files are not included in this repository.

## Final inference

Put the final checkpoint here:

```text
checkpoints/best_model_ResNet_full.pt
```

Then open `notebooks/cifar100_project.ipynb` and run the cells from top to bottom.
The notebook loads the checkpoint, runs TTA and writes `submission_v16.csv`.

The checkpoint is not bundled in this archive because it was not part of the
uploaded notebook file. Add your own copy from the training environment if you
want the repository to run inference immediately.

## Training

The training implementation is in `src/train.py`. It uses:

- AdamW
- OneCycleLR
- Cross-entropy with label smoothing
- Random crop and horizontal flip
- CutMix

A full 120-epoch training run can take a while and requires the dataset and a
suitable compute environment. The notebook is configured for inference with the
already-trained final checkpoint, not to launch training automatically.

## Reproducibility notes

The original final model was trained on all 50,000 labeled training images for
120 epochs. Validation-based experiments were used earlier for model and
hyperparameter selection. The final full-data model therefore has no separate
validation score from that final training run.

The exact competition environment, data files, and checkpoint are external
inputs and are not redistributed here.
