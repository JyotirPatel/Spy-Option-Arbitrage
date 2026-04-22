import pandas as pd
from src.tp2.detection import detect_tp2_violations
from src.rr2.detection import detect_rr2_violations


def test_tp2_detector_returns_dataframe() -> None:
    df = pd.DataFrame([
        {"quote_date": "2024-01-01", "dte": 1, "strike": 100, "mid": 10.0},
        {"quote_date": "2024-01-01", "dte": 1, "strike": 110, "mid": 4.0},
        {"quote_date": "2024-01-01", "dte": 2, "strike": 100, "mid": 11.0},
        {"quote_date": "2024-01-01", "dte": 2, "strike": 110, "mid": 5.0},
    ])
    df["quote_date"] = pd.to_datetime(df["quote_date"])
    out = detect_tp2_violations(df)
    assert isinstance(out, pd.DataFrame)


def test_rr2_detector_returns_dataframe() -> None:
    df = pd.DataFrame([
        {"quote_date": "2024-01-01", "dte": 1, "strike": 100, "mid": 5.0},
        {"quote_date": "2024-01-01", "dte": 1, "strike": 110, "mid": 10.0},
        {"quote_date": "2024-01-01", "dte": 2, "strike": 100, "mid": 6.0},
        {"quote_date": "2024-01-01", "dte": 2, "strike": 110, "mid": 11.0},
    ])
    df["quote_date"] = pd.to_datetime(df["quote_date"])
    out = detect_rr2_violations(df)
    assert isinstance(out, pd.DataFrame)
