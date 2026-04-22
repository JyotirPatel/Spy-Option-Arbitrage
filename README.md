# Quant 2: TP2/RR2 Option Violation Research Repo

This repository is a **research-grade starter implementation** for the project inspired by the paper **Trading TP2 Option Violations**.

## Current data reality

This repo is built around the actual shape of your current `spy_options_data.csv` sample:

- the CSV is **not** a normal row-per-contract table
- each data row is a **trading day**
- each non-empty cell contains a **stringified Python dictionary** for one option contract
- trailing cells are empty

So the first required step is to **normalize** this wide daily export into a clean long-form options table.

## What is included

### 1) Local data engineering and research pipeline

These parts are meant to run **locally**:

- normalization of the malformed wide CSV
- schema / quality checks
- research-universe building
- TP2 scan for calls
- RR2 scan for puts
- simple backtest scaffold
- local transformer feature export

### 2) Colab-only transformer training

The transformer is split out on purpose:

- **feature building stays local**
- **training happens on Colab GPU only**

This matches your requirement that CPU/local environments should handle all normal work, while the transformer runs only on Colab.

## Important honesty checkpoint

This is **not yet a strict paper replication** because the current dataset is:

- **SPY**, while the paper studies **SPX**
- missing confirmed access so far to:
  - forward prices
  - AM/PM settlement flags
  - VIX
  - SKEW
  - settlement index values

So this repo is designed as:

- a **clean data engineering + research repo** for your current dataset
- plus an upgrade path toward a closer paper replication later

## Install

### Local

```bash
pip install -r requirements.txt
```

### Colab for transformer only

```bash
pip install -r requirements-colab.txt
```

## Expected workflow

### Step 1: normalize the raw CSV locally

```bash
python scripts/normalize_dataset.py \
  --input /path/to/spy_options_data.csv \
  --output data/processed/options_long.parquet
```

### Step 2: profile locally

```bash
python scripts/profile_dataset.py \
  --input data/processed/options_long.parquet \
  --output-dir reports/profile
```

### Step 3: build research universe locally

```bash
python scripts/build_universe.py \
  --input data/processed/options_long.parquet \
  --output data/processed/options_research.parquet
```

### Step 4: scan TP2/RR2 locally

```bash
python scripts/run_tp2_rr2_scan.py \
  --input data/processed/options_research.parquet \
  --output-dir reports/violations
```

### Step 5: backtest locally

```bash
python scripts/run_backtest.py \
  --violations reports/violations/violations.parquet \
  --output-dir reports/backtest
```

### Step 6: build transformer features locally

```bash
python scripts/make_transformer_features.py \
  --input reports/violations/violations.parquet \
  --output artifacts/transformer/violation_features.parquet
```

### Step 7: train transformer on Colab GPU only

```bash
python scripts/train_transformer_colab.py \
  --input /content/drive/MyDrive/path/to/violation_features.parquet \
  --label-column target \
  --epochs 10 \
  --batch-size 256 \
  --output-dir /content/drive/MyDrive/path/to/model_outputs
```

By default the Colab training script rejects:
- non-Colab environments
- CPU-only runs

This is intentional.

## Repo layout

```text
src/
  config/
  data/
  analysis/
  tp2/
  rr2/
  backtest/
  models/
  utils/
scripts/
tests/
docs/
```

## Notes on the transformer

The paper uses interpretable regressions for market-condition analysis. This repo keeps that door open, but the transformer module is intentionally added as an **extension** for:

- violation persistence prediction
- correction-speed modeling
- trade filtering / ranking

That makes it a **project extension**, not a literal replacement for the paper's empirical regression claims.

See:
- `docs/current_data_status.md`
- `docs/local_vs_colab.md`
- `docs/colab_transformer.md`
