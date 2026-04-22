# Local vs Colab split

## Run locally

These modules are intended to run on your local machine:

- `scripts/normalize_dataset.py`
- `scripts/profile_dataset.py`
- `scripts/build_universe.py`
- `scripts/run_tp2_rr2_scan.py`
- `scripts/run_backtest.py`
- `scripts/make_transformer_features.py`

## Run on Colab only

- `scripts/train_transformer_colab.py`

Reason: the transformer path depends on PyTorch and is configured as GPU-first. All non-transformer work stays local and lightweight.
