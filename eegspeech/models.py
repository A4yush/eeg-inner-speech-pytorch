"""EEGNet (Lawhern et al., 2018) in PyTorch, plus a low-rank adapter for per-person tuning."""
import torch
import torch.nn as nn


class EEGNet(nn.Module):
    def __init__(self, n_ch=128, n_times=320, n_classes=4, F1=8, D=2, F2=16, k1=64, drop=0.5):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False), nn.BatchNorm2d(F1))
        self.spatial = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D),
            nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        with torch.no_grad():
            n_feat = self.features(torch.zeros(1, n_ch, n_times)).shape[1]
        self.classifier = nn.Linear(n_feat, n_classes)

    def features(self, x):
        x = self.separable(self.spatial(self.temporal(x.unsqueeze(1))))
        return x.flatten(1)

    def forward(self, x):
        return self.classifier(self.features(x))


class LowRankAdapter(nn.Module):
    """Per-person channel re-mixing W = I + A B (rank r), applied before a frozen EEGNet.

    The shared model stays frozen; only A, B (2 * n_ch * r parameters) and the final
    classifier are trained on the new person's calibration trials. Same idea as LoRA,
    applied to the input channel space where people differ most (head shape, cap fit).
    """
    def __init__(self, base: EEGNet, n_ch=128, rank=4):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        for p in self.base.classifier.parameters():
            p.requires_grad = True
        self.A = nn.Parameter(torch.zeros(n_ch, rank))
        self.B = nn.Parameter(torch.randn(rank, n_ch) * 0.01)

    def forward(self, x):
        x = x + torch.einsum("cr,rk,bkt->bct", self.A, self.B, x)
        return self.base(x)
