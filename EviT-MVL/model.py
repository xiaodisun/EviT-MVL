import torch
from torch import nn


class EviTMVL(nn.Module):
    """View-specific evidence heads and evidential teacher construction."""

    def __init__(self, view_dims, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.collectors = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, num_classes), nn.Softplus())
            for dim in view_dims
        )

    def forward(self, views):
        evidence = torch.stack([
            collector(view) for collector, view in zip(self.collectors, views)
        ])
        consistent = evidence.amin(dim=0)
        residual = evidence - consistent
        uncertainty = self.num_classes / (evidence + 1).sum(dim=-1, keepdim=True)
        complementary = ((1 - uncertainty) * residual).sum(dim=0)
        fused = consistent + complementary
        return evidence + 1, consistent + 1, complementary + 1, fused + 1
