from __future__ import annotations

from enum import Enum
from typing import NamedTuple

import numpy as np
from scipy.stats import norm

try:
    from py_vollib.black_scholes_merton import black_scholes_merton as vollib_bsm
except Exception:  # pragma: no cover
    vollib_bsm = None


class OptionType(str, Enum):
    CALL = "call"
    PUT = "put"


class Greeks(NamedTuple):
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float


def _safe_inputs(
    spot: float,
    strike: float,
    maturity: float,
    vol: float,
) -> tuple[float, float, float, float]:
    return max(spot, 1e-12), max(strike, 1e-12), max(maturity, 1e-10), max(vol, 1e-8)


def _d1_d2(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
) -> tuple[float, float]:
    s, k, t, sigma = _safe_inputs(spot, strike, maturity, vol)
    d1 = (np.log(s / k) + (rate + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    return float(d1), float(d2)


def bs_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    option_type: OptionType | str,
) -> float:
    """
    Black-Scholes-Merton price under risk-neutral dynamics.

    PDE: dV/dt + 0.5*sigma^2*S^2*d2V/dS2 + r*S*dV/dS - r*V = 0
    """
    otype = OptionType(option_type)
    d1, d2 = _d1_d2(spot, strike, maturity, rate, vol)
    discounted_k = strike * np.exp(-rate * maturity)
    if otype == OptionType.CALL:
        return float(spot * norm.cdf(d1) - discounted_k * norm.cdf(d2))
    return float(discounted_k * norm.cdf(-d2) - spot * norm.cdf(-d1))


def bs_price_vollib(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    option_type: OptionType | str,
    dividend_yield: float = 0.0,
) -> float:
    if vollib_bsm is None:
        return bs_price(spot, strike, maturity, rate, vol, option_type)
    flag = "c" if OptionType(option_type) == OptionType.CALL else "p"
    return float(vollib_bsm(flag, spot, strike, maturity, rate, vol, dividend_yield))


def bs_price_vectorized(
    spot: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    rate: np.ndarray | float,
    vol: np.ndarray,
    option_type: np.ndarray,
) -> np.ndarray:
    """Vectorized BS price (kept for API compatibility; delegates to the fast path)."""
    return bs_price_vectorized_fast(spot, strike, maturity, rate, vol, option_type)


def greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    option_type: OptionType | str,
) -> Greeks:
    otype = OptionType(option_type)
    d1, d2 = _d1_d2(spot, strike, maturity, rate, vol)
    s, _, t, sigma = _safe_inputs(spot, strike, maturity, vol)
    sqrt_t = np.sqrt(t)
    pdf_d1 = norm.pdf(d1)
    discount = np.exp(-rate * t)

    delta = norm.cdf(d1) if otype == OptionType.CALL else norm.cdf(d1) - 1.0
    gamma = pdf_d1 / (s * sigma * sqrt_t)
    vega = s * pdf_d1 * sqrt_t

    if otype == OptionType.CALL:
        theta = (
            -(s * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - rate * strike * discount * norm.cdf(d2)
        )
        rho = strike * t * discount * norm.cdf(d2)
    else:
        theta = (
            -(s * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + rate * strike * discount * norm.cdf(-d2)
        )
        rho = -strike * t * discount * norm.cdf(-d2)

    return Greeks(
        delta=float(delta),
        gamma=float(gamma),
        theta=float(theta),
        vega=float(vega),
        rho=float(rho),
    )


def bs_price_vectorized_fast(
    spot: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    rate: np.ndarray | float,
    vol: np.ndarray,
    option_type: np.ndarray,
) -> np.ndarray:
    """
    Fully vectorized Black-Scholes-Merton price (no Python loop, no np.vectorize).
    `option_type` may be an array of "call"/"put" (or OptionType) values.
    """
    s = np.asarray(spot, dtype=float)
    k = np.asarray(strike, dtype=float)
    t = np.asarray(maturity, dtype=float)
    r = np.full_like(s, float(rate), dtype=float) if np.isscalar(rate) else np.asarray(rate, dtype=float)
    sigma = np.asarray(vol, dtype=float)

    s = np.maximum(s, 1e-12)
    k = np.maximum(k, 1e-12)
    t = np.maximum(t, 1e-10)
    sigma = np.maximum(sigma, 1e-8)

    sqrt_t = np.sqrt(t)
    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    dk = k * np.exp(-r * t)

    is_call = np.asarray([OptionType(x) == OptionType.CALL for x in np.atleast_1d(option_type)], dtype=bool)
    call = s * norm.cdf(d1) - dk * norm.cdf(d2)
    put = dk * norm.cdf(-d2) - s * norm.cdf(-d1)
    return np.where(is_call, call, put)


def greeks_vectorized(
    spot: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    rate: np.ndarray | float,
    vol: np.ndarray,
    option_type: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Fully vectorized greeks for a row of options.
    `option_type` may be an array of "call"/"put" (or OptionType) values.
    Returns a dict of arrays: delta, gamma, theta, vega, rho.
    """
    s = np.asarray(spot, dtype=float)
    k = np.asarray(strike, dtype=float)
    t = np.asarray(maturity, dtype=float)
    r = np.full_like(s, float(rate), dtype=float) if np.isscalar(rate) else np.asarray(rate, dtype=float)
    sigma = np.asarray(vol, dtype=float)

    s = np.maximum(s, 1e-12)
    k = np.maximum(k, 1e-12)
    t = np.maximum(t, 1e-10)
    sigma = np.maximum(sigma, 1e-8)

    sqrt_t = np.sqrt(t)
    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = norm.pdf(d1)
    discount = np.exp(-r * t)

    is_call = np.asarray([OptionType(x) == OptionType.CALL for x in np.atleast_1d(option_type)], dtype=bool)

    cdf_d1 = norm.cdf(d1)
    cdf_d2 = norm.cdf(d2)
    cdf_nd2 = norm.cdf(-d2)

    delta = np.where(is_call, cdf_d1, cdf_d1 - 1.0)
    gamma = pdf_d1 / (s * sigma * sqrt_t)
    vega = s * pdf_d1 * sqrt_t

    theta_call = -(s * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * k * discount * cdf_d2
    theta_put = -(s * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * k * discount * cdf_nd2
    theta = np.where(is_call, theta_call, theta_put)

    rho_call = k * t * discount * cdf_d2
    rho_put = -k * t * discount * cdf_nd2
    rho = np.where(is_call, rho_call, rho_put)

    return {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega, "rho": rho}
