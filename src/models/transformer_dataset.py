from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class SequenceExample:
    x: torch.Tensor
    y: torch.Tensor


class ViolationSequenceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_column: str, feature_columns: list[str] | None = None):
        feature_columns = feature_columns or [
            c for c in df.columns if c != label_column and pd.api.types.is_numeric_dtype(df[c])
        ]
        safe = df.dropna(subset=feature_columns + [label_column]).copy()

        x = safe[feature_columns].astype(float).to_numpy(dtype=np.float32)
        y = safe[label_column].astype(float).to_numpy(dtype=np.float32)

        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)

        x = (x - mean) / std
        x = np.clip(x, -10.0, 10.0)

        self.feature_columns = feature_columns
        self.x = x.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> SequenceExample:
        x = torch.tensor(self.x[idx], dtype=torch.float32).unsqueeze(0)
        y = torch.tensor([self.y[idx]], dtype=torch.float32)
        return SequenceExample(x=x, y=y)
