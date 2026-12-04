"""Torch-backed architecture, imported only when the model is requested."""

import torch
from torch import Tensor, nn

from backend.core.features import FEATURE_DIM
from backend.core.types import ActivityLabel


class ActivityGRU(nn.Module):
    """Input is a batch of normalized frame vectors in time order."""

    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(2 * FEATURE_DIM, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(64, len(ActivityLabel))

    def forward(self, frames: Tensor) -> Tensor:
        delta = torch.diff(frames, dim=1, prepend=frames[:, :1])
        sequence, _ = self.gru(torch.cat((frames, delta), dim=-1))
        logits: Tensor = self.head(sequence[:, -1])
        return logits
