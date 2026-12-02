import torch
from torch import nn


class ResBlock(nn.Module):
    """Residual block with a projection shortcut when shapes differ."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(c_out)

        self.conv2 = nn.Conv2d(
            c_out, c_out, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(c_out)

        if stride != 1 or c_in != c_out:
            self.skip_conv = nn.Conv2d(
                c_in, c_out, kernel_size=1, stride=stride, bias=False
            )
            self.skip_bn = nn.BatchNorm2d(c_out)
        else:
            self.skip_conv = None
            self.skip_bn = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.skip_conv is None:
            skip = x
        else:
            skip = self.skip_bn(self.skip_conv(x))

        return torch.relu(out + skip)


class MyResNet(nn.Module):
    """Custom ResNet-style model for 32x32 CIFAR-100 images."""

    def __init__(self, num_classes: int = 100):
        super().__init__()

        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)

        self.block1 = ResBlock(64, 128)
        self.block2 = ResBlock(128, 128)

        self.block3 = ResBlock(128, 256, stride=2)
        self.block4 = ResBlock(256, 256)

        self.block5 = ResBlock(256, 512, stride=2)
        self.block6 = ResBlock(512, 512)

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.conv1(x)))

        x = self.block1(x)
        x = self.block2(x)

        x = self.block3(x)
        x = self.block4(x)

        x = self.block5(x)
        x = self.block6(x)

        x = x.mean(dim=(2, 3))
        return self.fc(x)
