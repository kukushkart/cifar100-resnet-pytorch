import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def random_flip(xb: torch.Tensor) -> torch.Tensor:
    mask = torch.rand(len(xb), device=xb.device) < 0.5
    return torch.where(mask[:, None, None, None], xb.flip(3), xb)


def random_crop(xb: torch.Tensor, pad: int = 4) -> torch.Tensor:
    batch_size, channels, height, width = xb.shape
    padded = nn.functional.pad(xb, (pad, pad, pad, pad))

    top = torch.randint(0, 2 * pad + 1, (batch_size,), device=xb.device)
    left = torch.randint(0, 2 * pad + 1, (batch_size,), device=xb.device)

    rows = top[:, None] + torch.arange(height, device=xb.device)
    cols = left[:, None] + torch.arange(width, device=xb.device)
    batch = torch.arange(batch_size, device=xb.device)[:, None, None]

    return padded[
        batch,
        :,
        rows[:, :, None],
        cols[:, None, :]
    ].permute(0, 3, 1, 2)


def augment_batch(xb: torch.Tensor) -> torch.Tensor:
    return random_flip(random_crop(xb, pad=4))


def cutmix(xb: torch.Tensor, yb: torch.Tensor, alpha: float = 1.0):
    batch_size, _, height, width = xb.shape
    lam = np.random.beta(alpha, alpha)
    perm = torch.randperm(batch_size, device=xb.device)

    cut_h = int(height * np.sqrt(1.0 - lam))
    cut_w = int(width * np.sqrt(1.0 - lam))
    cy = np.random.randint(height)
    cx = np.random.randint(width)

    y1 = max(cy - cut_h // 2, 0)
    y2 = min(cy + cut_h // 2, height)
    x1 = max(cx - cut_w // 2, 0)
    x2 = min(cx + cut_w // 2, width)

    mixed = xb.clone()
    mixed[:, :, y1:y2, x1:x2] = xb[perm, :, y1:y2, x1:x2]

    lam = 1.0 - ((y2 - y1) * (x2 - x1) / (height * width))
    return mixed, yb, yb[perm], lam


def train_full(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epochs: int = 120,
    learning_rate: float = 3e-3,
    batch_size: int = 128,
    label_smoothing: float = 0.1,
    weight_decay: float = 5e-4,
    cutmix_probability: float = 0.5,
    save_path: str = "checkpoints/best_model_ResNet_full.pt",
):
    """Train on all supplied labeled data and save the final epoch weights."""
    device = next(model.parameters()).device
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    steps_per_epoch = math.ceil(len(images) / batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
    )

    use_cuda_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16

    for epoch in range(epochs):
        start = time.time()
        model.train()
        permutation = torch.randperm(len(images), device=device)
        running_loss = 0.0

        for start_idx in range(0, len(images), batch_size):
            indices = permutation[start_idx:start_idx + batch_size]
            xb = augment_batch(images[indices])
            yb = labels[indices]

            optimizer.zero_grad(set_to_none=True)

            if cutmix_probability > 0 and np.random.rand() < cutmix_probability:
                xb, ya, yb2, lam = cutmix(xb, yb)
                with torch.autocast(
                    device_type="cuda",
                    dtype=amp_dtype,
                    enabled=use_cuda_amp,
                ):
                    logits = model(xb)
                    loss = (
                        lam * criterion(logits, ya)
                        + (1.0 - lam) * criterion(logits, yb2)
                    )
            else:
                with torch.autocast(
                    device_type="cuda",
                    dtype=amp_dtype,
                    enabled=use_cuda_amp,
                ):
                    logits = model(xb)
                    loss = criterion(logits, yb)

            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * len(yb)

        print(
            f"epoch {epoch + 1:03d}/{epochs}: "
            f"train loss {running_loss / len(images):.3f}, "
            f"lr {optimizer.param_groups[0]['lr']:.2e}, "
            f"{time.time() - start:.0f} s"
        )

    torch.save(model.state_dict(), save_path)
    print(f"Saved final-epoch weights to: {save_path}")
    return model
