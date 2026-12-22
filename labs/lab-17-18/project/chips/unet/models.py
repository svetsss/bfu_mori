from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights"


class Residual(nn.Module):
    # задаёт свёртки и переход между уровнями
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = nn.Identity() if stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    # складывает выход блока с входом после проекции
    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(y)) + self.downsample(x))


class Net(nn.Module):
    # собирает энкодер и декодер модели H
    def __init__(self):
        super().__init__()
        # собирает уровень из двух остаточных блоков
        def level(cin, cout):
            return nn.Sequential(Residual(cin, cout, 2), Residual(cout, cout, 1))
        first = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64),
            nn.ReLU(), nn.MaxPool2d(3, 2, 1),
            nn.Sequential(Residual(64, 64, 1), Residual(64, 64, 1)))
        self.enc = nn.ModuleList([first, level(64, 128), level(128, 256), level(256, 512)])
        self.proj = nn.ModuleList(nn.Conv2d(c, 48, 1) for c in [64, 128, 256, 512])
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.ReLU()
        ) for _ in range(4))
        self.head = nn.Conv2d(48, 1, 1)

    # объединяет признаки четырёх уровней
    def forward(self, x):
        feats = []
        for layer in self.enc:
            x = layer(x)
            feats.append(x)
        z = None
        for i in [3, 2, 1, 0]:
            f = self.proj[i](feats[i])
            if z is not None:
                f = f + F.interpolate(z, scale_factor=2, mode="nearest")
            z = self.blocks[i](f)
        return F.interpolate(self.head(z), scale_factor=4, mode="bilinear",
                             align_corners=False)[:, 0]
