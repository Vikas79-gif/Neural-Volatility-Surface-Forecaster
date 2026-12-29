from __future__ import annotations

import numpy as np

from src.pricing.black_scholes import (
    bs_price,
    bs_price_vectorized_fast,
    greeks,
    greeks_vectorized,
)
from src.pricing.iv_solver import implied_volatility, implied_volatility_vectorized


def test_implied_volatility_recovers_true_sigma() -> None:
    sigma_true = 0.25
    price = bs_price(spot=100.0, strike=105.0, maturity=0.5, rate=0.03, vol=sigma_true, option_type="call")
    sigma_hat = implied_volatility(
        market_price=price,
        spot_price=100.0,
        strike=105.0,
        time_to_expiry=0.5,
        risk_free_rate=0.03,
        option_type="call",
    )
    assert abs(sigma_hat - sigma_true) < 1e-3


def test_vectorized_iv_solver() -> None:
    sigmas = np.array([0.15, 0.2, 0.3])
    prices = np.array(
        [
            bs_price(100.0, 90.0, 0.25, 0.02, sigmas[0], "call"),
            bs_price(100.0, 100.0, 0.5, 0.02, sigmas[1], "call"),
            bs_price(100.0, 110.0, 1.0, 0.02, sigmas[2], "put"),
        ]
    )
    out = implied_volatility_vectorized(
        market_price=prices,
        spot_price=np.array([100.0, 100.0, 100.0]),
        strike=np.array([90.0, 100.0, 110.0]),
        time_to_expiry=np.array([0.25, 0.5, 1.0]),
        risk_free_rate=0.02,
        option_type=np.array(["call", "call", "put"]),
    )
    assert np.allclose(out, sigmas, atol=1e-3)


def test_vectorized_greeks_match_scalar() -> None:
    rng = np.random.default_rng(1)
    n = 200
    spot = 180.0
    strike = np.round(rng.uniform(0.7 * spot, 1.3 * spot, n), 2)
    ttm = rng.uniform(0.02, 1.2, n)
    sigma = rng.uniform(0.1, 0.6, n)
    rate = 0.03
    opt = rng.choice(["call", "put"], n)

    vec = greeks_vectorized(
        np.full(n, spot), strike, ttm, rate, sigma, opt
    )
    for greek in ["delta", "gamma", "theta", "vega", "rho"]:
        scalar = np.array(
            [
                getattr(greeks(spot, float(k), float(t), rate, float(s), o), greek)
                for k, t, s, o in zip(strike, ttm, sigma, opt)
            ]
        )
        assert np.allclose(vec[greek], scalar, atol=1e-12, equal_nan=True), greek


def test_vectorized_iv_matches_scalar_implementation() -> None:
    rng = np.random.default_rng(2)
    n = 200
    spot = 180.0
    strike = np.round(rng.uniform(0.7 * spot, 1.3 * spot, n), 2)
    ttm = rng.uniform(0.02, 1.2, n)
    sigma = rng.uniform(0.1, 0.6, n)
    rate = 0.03
    opt = rng.choice(["call", "put"], n)

    prices = np.array(
        [bs_price(spot, float(k), float(t), rate, float(s), o) for k, t, s, o in zip(strike, ttm, sigma, opt)]
    )
    vec = implied_volatility_vectorized(prices, np.full(n, spot), strike, ttm, rate, opt)
    scalar = np.array(
        [
            implied_volatility(float(p), spot, float(k), float(t), rate, o)
            for p, k, t, o in zip(prices, strike, ttm, opt)
        ]
    )
    assert np.allclose(vec, scalar, atol=1e-6, equal_nan=True)


def test_vectorized_bs_price_matches_scalar() -> None:
    rng = np.random.default_rng(3)
    n = 200
    spot = 180.0
    strike = np.round(rng.uniform(0.7 * spot, 1.3 * spot, n), 2)
    ttm = rng.uniform(0.02, 1.2, n)
    sigma = rng.uniform(0.1, 0.6, n)
    rate = 0.03
    opt = rng.choice(["call", "put"], n)

    vec = bs_price_vectorized_fast(np.full(n, spot), strike, ttm, rate, sigma, opt)
    scalar = np.array(
        [bs_price(spot, float(k), float(t), rate, float(s), o) for k, t, s, o in zip(strike, ttm, sigma, opt)]
    )
    assert np.allclose(vec, scalar, atol=1e-12, equal_nan=True)
