from __future__ import annotations

import pandas as pd


VALID_STRATEGIES = {"T1", "T2", "K1", "K2"}



def attach_gross_exposure(violations: pd.DataFrame) -> pd.DataFrame:
    out = violations.copy()
    out["gross_exposure"] = out["lhs"].abs() + out["rhs"].abs()
    out["premium"] = (out["rhs"] - out["lhs"]).where(out["option_type"] == "call", out["lhs"] - out["rhs"])
    return out



def simple_severity_rank_backtest(violations: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    if violations.empty:
        return violations.copy()
    out = attach_gross_exposure(violations)
    out = out.sort_values(["quote_date", "severity"], ascending=[True, False])
    out["rank_within_day"] = out.groupby(["quote_date", "option_type"]).cumcount() + 1
    out = out[out["rank_within_day"] <= top_n].copy()
    out["normalized_premium"] = out["premium"] / out["gross_exposure"].replace(0, pd.NA)
    return out.reset_index(drop=True)
