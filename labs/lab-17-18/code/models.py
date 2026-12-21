"""Две ветви сегментации царапин. Модели возвращают по одному логиту на пиксель."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights"


class Residual(nn.Module):
    """Базовый остаточный блок ResNet-18."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        # На границах уровней меняются число каналов и шаг сетки.
        self.downsample = nn.Identity() if stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(y)) + self.downsample(x))


class Net(nn.Module):
    """Ветвь Hc с суммированием признаков четырёх разрешений."""
    def __init__(self):
        super().__init__()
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


class Seg(nn.Module):
    """Ветвь S. Читаем конфигурацию MiT-B0 с диска, без запросов к сети."""
    def __init__(self, initial=None):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation, SegformerConfig
        cfg = SegformerConfig.from_pretrained(WEIGHTS, local_files_only=True)
        cfg.num_labels = 1
        model = SegformerForSemanticSegmentation(cfg)
        # Только для нового обучения. При обычном запуске все слои берём из S.pt.
        if initial is not None:
            state = torch.load(initial, map_location="cpu", weights_only=True)
            missing, extra = model.load_state_dict(state, strict=False)
            assert all(k.startswith("decode_head.") for k in missing)
            assert all(k.startswith("classifier.") for k in extra)
        self.enc = model.segformer
        self.head = model.decode_head
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.BatchNorm2d)):
                layer.register_forward_pre_hook(lambda module, args: (args[0].contiguous(),))

    def forward(self, x):
        feats = self.enc(x, output_hidden_states=True, return_dict=True).hidden_states
        z = self.head(feats)
        return F.interpolate(z, x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


def load_models(weights=WEIGHTS):
    result = []
    for name, cls in [("Hc", Net), ("S", Seg)]:
        ck = torch.load(weights / (name + ".pt"), map_location="cpu", weights_only=True)
        net = cls()
        net.load_state_dict(ck["state"], strict=True)
        result.append((net.eval(), ck["metrics"]["size"]))
    return result
