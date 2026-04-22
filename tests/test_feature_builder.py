from __future__ import annotations

import pandas as pd

from src.models.feature_builder import build_transformer_feature_table


def test_feature_builder_outputs_target_and_core_features() -> None:
    df = pd.DataFrame(
        {
            "quote_date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "option_type": ["call", "call"],
            "k1": [100.0, 100.0],
            "k2": [110.0, 110.0],
            "t1": [7, 7],
            "t2": [14, 14],
            "lhs": [1.0, 1.1],
            "rhs": [1.2, 1.3],
            "severity": [0.2, 0.2],
        }
    )

    out = build_transformer_feature_table(df, lookback_days=2)
    assert "severity_ratio" in out.columns
    assert "term_gap" in out.columns
    assert "strike_gap" in out.columns
    assert "severity_lag_1" in out.columns
    assert "severity_lag_2" in out.columns
    assert "target" in out.columns
