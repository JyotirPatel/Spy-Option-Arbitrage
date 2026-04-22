from src.data.normalize_daily_wide import clean_contract_frame
import pandas as pd


def test_clean_contract_frame_basic() -> None:
    raw = pd.DataFrame([
        {
            "contractID": "SPY240102C00402000",
            "symbol": "SPY",
            "expiration": "2024-01-02",
            "strike": "402.00",
            "type": "call",
            "mark": "70.77",
            "bid": "70.68",
            "ask": "70.85",
            "volume": "130",
            "date": "2024-01-02",
            "implied_volatility": "1.24983",
            "delta": "0.99396",
        }
    ])
    out = clean_contract_frame(raw)
    assert out.loc[0, "contract_id"] == "SPY240102C00402000"
    assert out.loc[0, "option_type"] == "call"
    assert float(out.loc[0, "strike"]) == 402.0
    assert "dte" in out.columns
