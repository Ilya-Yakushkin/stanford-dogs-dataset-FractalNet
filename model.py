"""Фрактальная сеть с рекурсивным построением блоков."""

import random

from torch import nn

CHANNELS = (32, 48, 64, 96, 128)
DROPOUT = (0.0, 0.1, 0.2, 0.3, 0.4)


class Fractal(nn.Module):
    """f_(k+1)(x) = join(f_k(f_k(x)), conv(x)) с независимыми весами."""

    def __init__(self, level, input_channels, channels, dropout):
        super().__init__()
        self.level = level
        self.short = nn.Sequential(
            nn.Conv2d(input_channels, channels, 3, padding=1, bias=False),
            nn.Dropout(dropout),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        if level:
            self.first = Fractal(level - 1, input_channels, channels, dropout)
            self.second = Fractal(level - 1, channels, channels, dropout)

    def forward(self, x, column, local_drop):
        if self.level == 0 or column == 0:
            return self.short(x)
        if column is not None:
            # В глобальном режиме одна и та же глубина выбрана для всех блоков.
            return self.second(self.first(x, column - 1, local_drop), column - 1, local_drop)
        omit_short = local_drop and random.random() < local_drop
        omit_deep = local_drop and random.random() < local_drop
        if omit_short and omit_deep:
            omit_short = random.random() < 0.5
            omit_deep = not omit_short
        if omit_short:
            return self.second(self.first(x, None, local_drop), None, local_drop)
        if omit_deep:
            return self.short(x)
        deep = self.second(self.first(x, None, local_drop), None, local_drop)
        return (self.short(x) + deep) * 0.5


class FractalNet(nn.Module):
    """Пять блоков FractalNet с путями длины 1, 2 и 4 свёртки."""

    def __init__(self, classes):
        super().__init__()
        self.blocks = nn.ModuleList(
            Fractal(2, incoming, outgoing, dropout)
            for incoming, outgoing, dropout in zip((3, *CHANNELS), CHANNELS, DROPOUT)
        )
        self.downsample = nn.MaxPool2d(2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(CHANNELS[-1], classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")

    def forward(self, x):
        # При оценке drop-path выключен, оба входа каждого join усредняются.
        column = None
        if self.training and random.random() < 0.5:
            column = random.randrange(3)
        for block in self.blocks:
            x = self.downsample(block(x, column, 0.15 if self.training else 0.0))
        return self.classifier(self.pool(x).flatten(1))
