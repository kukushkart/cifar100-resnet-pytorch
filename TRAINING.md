# Training from scratch

The final model in the competition was trained for 120 epochs on all 50,000
labeled training images. The helper implementation is in `src/train.py`.

A minimal outline:

```python
import numpy as np
import torch

from src.model import MyResNet
from src.train import train_full

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_file = np.load("data/cifar100-train.npz")
images = train_file["training_images"]
labels = train_file["training_labels"]

# Calculate channel statistics from the training images.
images_float = images.astype(np.float32) / 255.0
mean = images_float.mean(axis=(0, 1, 2))
std = images_float.std(axis=(0, 1, 2))

x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float() / 255.0
mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
x = (x - mean_t) / std_t
y = torch.from_numpy(labels).long().to(device)

torch.manual_seed(42)
np.random.seed(42)

model = MyResNet().to(device)
train_full(
    model,
    x,
    y,
    epochs=120,
    learning_rate=3e-3,
    batch_size=128,
    label_smoothing=0.1,
    weight_decay=5e-4,
    cutmix_probability=0.5,
    save_path="checkpoints/best_model_ResNet_full.pt",
)
```

This training run is compute-intensive. The inference notebook does not execute
training automatically.
