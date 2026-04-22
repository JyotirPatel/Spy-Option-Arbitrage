# Transformer training on Colab only

The TP2/RR2 normalization, profiling, universe construction, scans, and backtests are meant to run **locally**.

The transformer is intentionally separated so that **only training** happens on **Google Colab with GPU**.

## Local side first

Build the violation feature file locally:

```bash
python scripts/make_transformer_features.py \
  --input reports/violations/violations.parquet \
  --output artifacts/transformer/violation_features.parquet
```

Then upload or sync that file to Google Drive.

## Colab side

Install the Colab requirements:

```bash
pip install -r requirements-colab.txt
```

Train on Colab GPU:

```bash
python scripts/train_transformer_colab.py \
  --input /content/drive/MyDrive/path/to/violation_features.parquet \
  --label-column target \
  --epochs 10 \
  --batch-size 256 \
  --output-dir /content/drive/MyDrive/path/to/model_outputs
```

## Important guardrails

- By default, `train_transformer_colab.py` rejects non-Colab environments.
- By default, it also rejects CPU-only runs.
- You can override those guards with `--allow-non-colab` or `--allow-cpu` only for debugging.

## Intended use

This transformer extension is for:
- violation persistence prediction
- correction probability estimation
- trade filtering / ranking

It is **not** a replacement for the paper's interpretable regression analysis.
