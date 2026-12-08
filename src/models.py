"""PyTorch models. Tree/baseline models live in baselines.py (no torch import)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class PitchDataset(Dataset):
    def __init__(self, X: np.ndarray, pitch_idx: np.ndarray, y: np.ndarray):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.p = torch.as_tensor(pitch_idx, dtype=torch.long)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.p[i], self.y[i]


class StuffNet(nn.Module):
    """MLP over standardized pitch physics plus a learned pitch-type embedding.

    The embedding lets the network share structure across pitch types while still
    learning type-specific shapes (e.g. what counts as 'good' movement for a curveball
    is different from a sinker). Residual blocks with LayerNorm + dropout.
    """

    def __init__(self, n_features: int, n_pitch_types: int, emb_dim: int = 8,
                 hidden: int = 128, n_blocks: int = 3, dropout: float = 0.1,
                 use_embedding: bool = True):
        super().__init__()
        self.use_embedding = use_embedding
        self.emb = nn.Embedding(n_pitch_types, emb_dim) if use_embedding else None
        d_in = n_features + (emb_dim if use_embedding else 0)
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.BatchNorm1d(hidden), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(hidden, hidden))
            for _ in range(n_blocks)
        ])
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, p):
        if self.use_embedding:
            x = torch.cat([x, self.emb(p)], dim=1)
        h = self.inp(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h).squeeze(-1)
