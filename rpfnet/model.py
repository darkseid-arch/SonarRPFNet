"""Frequency pyramids, recurrent attention and polar/semantic prediction heads."""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    num_classes: int = 5
    backbone: str = "resnet50"
    channels: int = 256
    pyramid_depth: int = 4
    recurrent_steps: int = 2
    head_depth: int = 4
    pretrained: bool = False
    use_low: bool = True
    use_high: bool = True
    use_rram: bool = True

    def __post_init__(self):
        if self.num_classes < 1 or self.channels < 8 or self.channels % 4:
            raise ValueError("num_classes must be positive; channels must be a multiple of 4 >= 8")
        if min(self.pyramid_depth, self.recurrent_steps, self.head_depth) < 1:
            raise ValueError("Pyramid depth, recurrent steps and head depth must be positive")
        if self.backbone not in {"resnet50", "resnet101", "tiny"}:
            raise ValueError("Supported backbones: resnet50, resnet101, tiny")
        if self.pretrained and self.backbone == "tiny":
            raise ValueError("The demo backbone has no pretrained weights")

    def to_dict(self):
        return asdict(self)


def norm(channels):
    groups = min(32, channels // 4)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class Conv(nn.Sequential):
    def __init__(self, cin, cout, kernel=3, stride=1):
        super().__init__(nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
                         norm(cout), nn.ReLU(inplace=False))


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(Conv(channels, channels),
                                 nn.Conv2d(channels, channels, 3, padding=1, bias=False), norm(channels))

    def forward(self, x):
        return F.relu(x + self.net(x))


class Backbone(nn.Module):
    """Return C3/C4/C5 at strides 8, 16, 32; freeze ResNet batch statistics."""
    def __init__(self, name, pretrained):
        super().__init__()
        self.name = name
        if name == "tiny":
            self.stem = nn.Sequential(Conv(3, 16, stride=2), Conv(16, 24, stride=2))
            self.stages = nn.ModuleList([Conv(24, 32, stride=2), Conv(32, 48, stride=2),
                                         Conv(48, 64, stride=2)])
            self.out_channels = [32, 48, 64]
        else:
            from torchvision.models import resnet50, resnet101, ResNet50_Weights, ResNet101_Weights
            if name == "resnet50":
                network = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
            else:
                network = resnet101(weights=ResNet101_Weights.IMAGENET1K_V1 if pretrained else None)
            self.stem = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool, network.layer1)
            self.stages = nn.ModuleList([network.layer2, network.layer3, network.layer4])
            self.out_channels = [512, 1024, 2048]

    def train(self, mode=True):
        super().train(mode)
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def forward(self, x):
        x = self.stem(x)
        outputs = []
        for stage in self.stages:
            x = stage(x)
            outputs.append(x)
        return outputs


class PrimaryPyramid(nn.Module):
    """Residual hourglass with explicit low and high enhancement decoders (Figs. 4-6)."""
    def __init__(self, channels, depth):
        super().__init__()
        self.depth = depth
        self.encoder = nn.ModuleList([Residual(channels) for _ in range(depth)])
        self.low = nn.ModuleList([Residual(channels) for _ in range(depth - 1)])
        self.high = nn.ModuleList([nn.Sequential(nn.ConvTranspose2d(channels, channels, 2, 2),
                                                 norm(channels), nn.ReLU(), Residual(channels))
                                   for _ in range(depth - 1)])

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.encoder):
            if i:
                x = F.max_pool2d(x, 2, ceil_mode=True)
            x = block(x)
            skips.append(x)
        low = high = x
        for i, skip in enumerate(reversed(skips[:-1])):
            low = self.low[i](F.interpolate(low, size=skip.shape[-2:], mode="nearest") + skip)
            high = self.high[i](high)
            high = F.interpolate(high, size=skip.shape[-2:], mode="bilinear", align_corners=False) + skip
        return low, high


class FrequencyFusion(nn.Module):
    """Local projection (Eq. 8) with DFT-energy weights (Eqs. 9-12)."""
    def __init__(self, channels):
        super().__init__()
        self.scaling = nn.Parameter(torch.zeros(2))
        self.neighborhood = nn.Conv2d(channels, channels, 3, padding=1, bias=False)

    @staticmethod
    def energy(x):
        spectrum = torch.fft.fft2(x.float(), norm="forward")
        return spectrum.abs().square().sum((-2, -1), keepdim=True).mean(1, keepdim=True)

    def forward(self, low, high):
        weights = []
        for feature, scale in zip((low, high), self.scaling):
            exponent = (-0.5 * (self.energy(feature) - 0.1).square()).clamp(min=-60)
            weights.append((scale.sigmoid() * exponent.exp() / math.sqrt(2 * math.pi)).to(feature.dtype))
        return self.neighborhood(low) * weights[0], self.neighborhood(high) * weights[1]


class RecurrentCluster(nn.Module):
    def __init__(self, channels, steps):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.steps = steps

    def forward(self, x):
        h = x
        for _ in range(self.steps):
            h = F.relu(self.conv(h) + x)
        return h


class RRAM(nn.Module):
    """Two recurrent clusters per stream and a joint attention gate (Fig. 7)."""
    def __init__(self, channels, steps):
        super().__init__()
        self.low = nn.Sequential(RecurrentCluster(channels, steps), RecurrentCluster(channels, steps))
        self.high = nn.Sequential(RecurrentCluster(channels, steps), RecurrentCluster(channels, steps))
        self.low_proj = nn.Conv2d(channels, channels, 1)
        self.high_proj = nn.Conv2d(channels, channels, 1)
        self.attention = nn.Conv2d(channels, 1, 1)

    def forward(self, low, high):
        left, right = low + self.low(low), high + self.high(high)
        attention = self.attention(F.relu(self.low_proj(left) + self.high_proj(right))).sigmoid()
        return (low + high) * attention


class PFN(nn.Module):
    def __init__(self, config, backbone_channels):
        super().__init__()
        c = config.channels
        self.config = config
        self.lateral = nn.ModuleList([nn.Conv2d(cin, c, 1) for cin in backbone_channels])
        self.extra = nn.ModuleList([Conv(c, c, stride=2), Conv(c, c, stride=2)])
        self.pyramids = nn.ModuleList([PrimaryPyramid(c, config.pyramid_depth) for _ in range(5)])
        self.fusions = nn.ModuleList([FrequencyFusion(c) for _ in range(5)])
        self.rrams = nn.ModuleList([RRAM(c, config.recurrent_steps) for _ in range(5)])

    def forward(self, features):
        values = [layer(x) for layer, x in zip(self.lateral, features)]
        for i in (1, 0):
            values[i] = values[i] + F.interpolate(values[i + 1], size=values[i].shape[-2:], mode="nearest")
        for layer in self.extra:
            values.append(layer(values[-1]))
        results = []
        for x, pyramid, fusion, rram in zip(values, self.pyramids, self.fusions, self.rrams):
            low, high = pyramid(x)
            low = low if self.config.use_low else x
            high = high if self.config.use_high else x
            low, high = fusion(low, high)
            results.append(rram(low, high) if self.config.use_rram else low + high)
        return results


class PolarHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config.channels
        self.classification = nn.Sequential(*[Conv(c, c) for _ in range(config.head_depth)])
        self.regression = nn.Sequential(*[Conv(c, c) for _ in range(config.head_depth)])
        self.cls = nn.Conv2d(c, config.num_classes, 3, padding=1)
        self.center = nn.Conv2d(c, 1, 3, padding=1)
        self.distance = nn.Conv2d(c, 36, 3, padding=1)
        self.angle = nn.Conv2d(c, 36, 3, padding=1)
        self.scales = nn.Parameter(torch.zeros(5))

    def forward(self, features):
        output = {key: [] for key in ("classification", "centerness", "distances", "angles")}
        for level, feature in enumerate(features):
            left, right = self.classification(feature), self.regression(feature)
            output["classification"].append(self.cls(left))
            output["centerness"].append(self.center(left))
            stride = 8 * 2 ** level
            output["distances"].append(F.softplus(self.distance(right) * self.scales[level].exp()) * stride + 1e-6)
            output["angles"].append(5.0 * self.angle(right).tanh())
        return output


class SemanticHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config.channels
        self.paths = nn.ModuleList([nn.Sequential(*[Conv(c, c) for _ in range(max(1, i))]) for i in range(3)])
        self.output = nn.Conv2d(c, config.num_classes, 1)

    def forward(self, features, image_size):
        size = features[0].shape[-2:]
        aligned = []
        for level, (path, x) in enumerate(zip(self.paths, features[:3])):
            for index, block in enumerate(path):
                x = block(x)
                if level:
                    next_level = max(0, level - index - 1)
                    x = F.interpolate(x, size=features[next_level].shape[-2:], mode="bilinear", align_corners=False)
            aligned.append(F.interpolate(x, size=size, mode="bilinear", align_corners=False))
        fused = sum(aligned)
        return F.interpolate(self.output(fused), size=image_size, mode="bilinear", align_corners=False)


class RPFNet(nn.Module):
    strides = (8, 16, 32, 64, 128)

    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        self.backbone = Backbone(self.config.backbone, self.config.pretrained)
        self.pfn = PFN(self.config, self.backbone.out_channels)
        self.head = PolarHead(self.config)
        self.semantic = SemanticHead(self.config)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])
        for module in (self.pfn, self.head, self.semantic):
            for layer in module.modules():
                if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.normal_(layer.weight, std=.01)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
        nn.init.constant_(self.head.cls.bias, -math.log(99.0))

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3 or min(images.shape[-2:]) < 32:
            raise ValueError("Expected Bx3xHxW images with H,W >= 32")
        features = self.pfn(self.backbone((images - self.mean) / self.std))
        output = self.head(features)
        output["semantic"] = self.semantic(features, images.shape[-2:])
        output["image_size"] = tuple(images.shape[-2:])
        return output
