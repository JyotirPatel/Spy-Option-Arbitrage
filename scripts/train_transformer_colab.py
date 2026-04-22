from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.models.transformer_dataset import ViolationSequenceDataset
from src.models.transformer_model import ViolationTransformer


def collate_fn(batch):
    x = torch.stack([b.x for b in batch], dim=0).squeeze(1)
    y = torch.stack([b.y for b in batch], dim=0).squeeze(-1)
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Train transformer on TP2/RR2 violation features in Colab.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--label-column", default="target")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = pd.read_csv(args.input)
    numeric_features = [c for c in df.columns if c != args.label_column and c != "quote_date"]
    dataset = ViolationSequenceDataset(df, label_column=args.label_column, feature_columns=numeric_features)

    if "quote_day_index" in df.columns:
        order = df["quote_day_index"].argsort().to_numpy()
    else:
        order = df.index.to_numpy()

    split = int(len(order) * 0.8)
    train_idx = order[:split]
    val_idx = order[split:]

    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)

    model = ViolationTransformer(input_dim=len(numeric_features)).to(device)

    y_train = df.iloc[train_idx][args.label_column].astype(float)
    n_pos = max((y_train == 1).sum(), 1)
    n_neg = max((y_train == 0).sum(), 1)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    best_path = outdir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x).squeeze(-1)
            loss = criterion(logits, y)
            if torch.isnan(loss):
                raise RuntimeError("Loss became NaN during training. Check input features.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += float(loss.item()) * len(x)
            train_count += len(x)

        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                logits = model(x).squeeze(-1)
                loss = criterion(logits, y)
                val_loss += float(loss.item()) * len(x)
                val_count += len(x)

        train_loss /= max(train_count, 1)
        val_loss /= max(val_count, 1)
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": len(numeric_features),
                    "feature_columns": numeric_features,
                    "label_column": args.label_column,
                },
                best_path,
            )

    print(f"Saved best model to {best_path}")


if __name__ == "__main__":
    main()
