from __future__ import annotations


def call_payoff(spot: float, strike: float) -> float:
    return max(float(spot) - float(strike), 0.0)



def put_payoff(spot: float, strike: float) -> float:
    return max(float(strike) - float(spot), 0.0)
