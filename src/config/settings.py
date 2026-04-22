from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field


class NormalizationConfig(BaseModel):
    input_csv: Path
    output_path: Path
    chunk_log_every: int = 100
    write_csv_fallback: bool = False


class ResearchFilters(BaseModel):
    remove_zero_bid: bool = True
    min_abs_delta: float = 0.01
    max_abs_delta: float = 0.99
    min_volume: int = 1
    min_price: float = 0.0
    strike_rounding_mode: str = Field(default="ceil_available")
    max_strike_gap: float = 50.0


class TP2Config(BaseModel):
    use_forward_adjustment: bool = False
    forward_column_name: str | None = None
    spot_column_name: str | None = None
    option_price_column: str = "mid"
    settlement_type_column: str | None = None


class BacktestConfig(BaseModel):
    strategy_name: str = "T1"
    hold_to_expiry: bool = True
    execution_mode: str = "mid"
