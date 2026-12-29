"""Offline end-to-end demo: build a surface history, train, forecast.

Uses the committed sample options chain (no network) to demonstrate the full
ingest -> surface -> train -> forecast pipeline works.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.database import ForecastRepository, get_session_factory, init_db
from src.iv_surface.builder import SurfaceBuilder


def main() -> None:
    init_db()
    repo = ForecastRepository(get_session_factory())

    # 1) Build the reference surface from the committed sample chain.
    df = pd.read_csv("data/processed/sample_options_chain.csv", parse_dates=["timestamp", "expiry"])
    builder = SurfaceBuilder()
    snap = builder.build_surface(df)
    base_grid = snap.iv_grid  # [expiry, strike]
    print(f"reference surface: grid={base_grid.shape} IV=[{np.nanmin(base_grid):.3f},{np.nanmax(base_grid):.3f}]")

    # 2) Synthesize a plausible surface history (daily) so the model has training
    #    data. This stands in for a live backfill, which needs network access.
    n_hist = 60
    lookback, horizon, epochs = 8, 1, 6
    required = lookback + horizon + 10
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    rng = np.random.default_rng(42)
    level = base_grid
    for i in range(n_hist):
        ts = start + timedelta(days=i)
        # gentle drift + small shock so the model has a learnable dynamic
        level = level * (1.0 + rng.normal(0.0, 0.004)) + rng.normal(0.0, 0.0015, level.shape)
        level = np.clip(level, 0.01, 2.0)
        repo.save_surface(snap.ticker, ts, snap.strike_axis, snap.expiry_axis, level)
    print(f"stored {n_hist} historical surfaces for SPY")

    # 3) Train a compact GRU (CPU) and produce a forecast.
    from src.api.service import ForecastService
    from src.ingestion.pipeline import OptionsIngestionPipeline
    from src.ingestion.yfinance_provider import YFinanceOptionsProvider, YFinanceProviderConfig
    from src.utils.paths import RAW_DIR

    provider = YFinanceOptionsProvider(YFinanceProviderConfig(cache_dir=RAW_DIR))
    service = ForecastService(
        ingestion=OptionsIngestionPipeline(provider=provider, raw_dir=RAW_DIR),
        surface_builder=builder,
        repository=repo,
    )
    t0 = time.perf_counter()
    res = service.train_model(
        ticker="SPY", model_name="gru", lookback=lookback,
        horizon=horizon, epochs=epochs, batch_size=16,
    )
    dt = time.perf_counter() - t0
    print(f"trained GRU in {dt:.1f}s | metrics={ {k: round(v, 4) for k, v in res.metrics.items()} }")
    print(f"checkpoint: {res.checkpoint}")

    # 4) Fetch and sanity-check the saved forecast.
    row = repo.latest_prediction("SPY")
    pred = np.asarray(row["prediction_grid"], dtype=float)
    latest = repo.latest_surface("SPY")
    actual = np.asarray(latest["iv_grid"], dtype=float)
    print(f"forecast grid: {pred.shape} | IV=[{pred.min():.3f},{pred.max():.3f}] | RMSE vs latest actual: {np.sqrt(np.mean((pred-actual)**2)):.4f}")
    print("OK: full ingest->surface->train->forecast pipeline ran.")


if __name__ == "__main__":
    main()
