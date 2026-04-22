from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass
class TP2Violation:
    quote_date: pd.Timestamp
    option_type: str
    k1: float
    k2: float
    t1: int
    t2: int
    lhs: float
    rhs: float
    severity: float


def _collapse_by_strike(df: pd.DataFrame, price_col: str) -> pd.Series:
    x = df[["strike", price_col]].dropna().copy()
    x["strike"] = pd.to_numeric(x["strike"], errors="coerce")
    x[price_col] = pd.to_numeric(x[price_col], errors="coerce")
    x = x.dropna(subset=["strike", price_col])

    # One price per strike in each (date, expiry) slice
    return x.groupby("strike", sort=True)[price_col].median()


def detect_tp2_violations(calls: pd.DataFrame, price_col: str = "mid") -> pd.DataFrame:
    records: list[dict] = []
    grouped = calls.groupby("quote_date", sort=True)

    for quote_date, day in grouped:
        by_exp = {int(dte): g.copy() for dte, g in day.groupby("dte")}
        dtes = sorted(by_exp.keys())

        for i, t1 in enumerate(dtes):
            for t2 in dtes[i + 1:]:
                d1 = _collapse_by_strike(by_exp[t1], price_col)
                d2 = _collapse_by_strike(by_exp[t2], price_col)

                common = sorted(set(d1.index).intersection(d2.index))
                for a in range(len(common)):
                    for b in range(a + 1, len(common)):
                        k1, k2 = common[a], common[b]

                        lhs = float(d1.loc[k1]) * float(d2.loc[k2])
                        rhs = float(d2.loc[k1]) * float(d1.loc[k2])

                        if lhs < rhs:
                            records.append({
                                "quote_date": quote_date,
                                "option_type": "call",
                                "k1": float(k1),
                                "k2": float(k2),
                                "t1": int(t1),
                                "t2": int(t2),
                                "lhs": lhs,
                                "rhs": rhs,
                                "severity": rhs - lhs,
                            })

    return pd.DataFrame.from_records(records)
