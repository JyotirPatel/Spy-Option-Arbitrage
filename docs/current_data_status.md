# Current data status

## What we learned from the uploaded sample

The current `spy_options_data.csv` is not a clean contract-level CSV.

Instead:
- header row is artificial numeric positions
- each actual row contains many cells
- each non-empty cell is a stringified Python dictionary for one contract
- this must be normalized before TP2/RR2 analysis

## Confirmed keys inside each option cell

From the uploaded sample:
- contractID
- symbol
- expiration
- strike
- type
- last
- mark
- bid
- bid_size
- ask
- ask_size
- volume
- open_interest
- date
- implied_volatility
- delta
- gamma
- theta
- vega
- rho

## Missing so far relative to the paper

Not yet confirmed in current data:
- forward prices
- settlement type (AM/PM)
- VIX
- SKEW
- settlement index / SET series

That means the repo currently supports:
- pure TP2 / RR2 scans on normalized SPY options
- paper-inspired backtests
- later upgrade path for closer SPX replication
