<div align="center">

# Neural Volatility Surface Forecaster

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![QuantLib](https://img.shields.io/badge/QuantLib-Pricing%20Engine-1F5A8A?style=for-the-badge)

</div>

An institutional-style quantitative research platform to model and forecast the **implied volatility (IV) surface** across strike and expiry dimensions using deep learning.

---

## 🚀 About The Project

This project treats volatility as a **surface evolution problem**, not a single-point prediction problem.

Given historical IV surfaces:
- Input: past `N` surfaces `[time, expiry, strike]`
- Output: future surface `[expiry, strike]`

The system is designed for:
- Volatility smile/skew dynamics
- Term structure shifts
- Regime transitions
- Forecast-vs-market visualization

---

## ✨ Key Features

- 📥 **Market Data Ingestion**: Pulls options chain snapshots (free default: Yahoo Finance).
- 🧮 **Pricing & IV Engine**: Black-Scholes pricing, Greeks, and robust IV inversion (Newton + Brent fallback).
- 🗺️ **Surface Construction**: Strike/expiry grids, interpolation, smoothing, and tensor storage.
- 🧠 **Neural Forecasting**: LSTM, GRU, CNN-LSTM, Transformer, Autoencoder, Conv3D.
- 📊 **Evaluation Stack**: RMSE, MAE, directional skew accuracy, cosine surface similarity.
- 🧪 **Research Utilities**: Regime tagging, feature engineering, notebooks.
- ⚡ **Serving Layer**: FastAPI endpoints + Streamlit dashboard.
- 🗄️ **Persistence**: SQLAlchemy + SQLite for raw chains, surfaces, forecasts, and metrics.

<img width="7224" height="3952" alt="Dashboard" src="https://github.com/user-attachments/assets/98f8021c-db83-46cc-a136-cf7805d4b368" />

---

## 🛠️ Tech Stack

### Quant & Data
- `numpy`, `pandas`, `scipy`, `statsmodels`
- `py_vollib`, `QuantLib`
- `yfinance` (default free provider)

### ML
- `PyTorch`
- `scikit-learn`
- Optional tracking: `MLflow`

### App Layer
- `FastAPI` + `Pydantic`
- `Streamlit`
- `Plotly`, `Matplotlib`, `Seaborn`
- `SQLAlchemy`

---

## 🧠 Core Quant Concepts (Quick Glossary)

- **Implied Volatility (IV)**: Volatility implied by market option prices under Black-Scholes.
- **Smile / Skew**: Cross-strike IV shape and directional slope.
- **Term Structure**: How IV changes across maturities.
- **Moneyness**: Relative strike/spot relationship (`K/S` or `log(K/S)`).
- **Risk-Neutral Pricing**: Pricing under a measure where discounted prices are martingales.
- **Greeks**: Sensitivities (`delta`, `gamma`, `theta`, `vega`, `rho`).

---

## 📂 Project Structure

```bash
Neural-Volatility-Surface-Forecaster/
├── data/
│   ├── raw/
│   ├── processed/
│   └── cached/
├── notebooks/
├── configs/
├── src/
│   ├── ingestion/
│   ├── pricing/
│   ├── iv_surface/
│   ├── preprocessing/
│   ├── features/
│   ├── datasets/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── visualization/
│   ├── api/
│   ├── database/
│   └── utils/
├── dashboard/
├── tests/
├── docker/
├── requirements.txt
├── main.py
└── README.md
```

---

## 🏗️ Architecture

### High-Level Data Flow

```mermaid
flowchart LR
    A["Options Data Provider"] --> B["Ingestion + Cache"]
    B --> C["IV Engine (Newton + Brent)"]
    C --> D["Surface Builder (Grid + Interpolation + Smoothing)"]
    D --> E["Surface Tensor Store [T,E,K]"]
    E --> F["Model Training (LSTM/GRU/CNN-LSTM/Transformer/AE/Conv3D)"]
    F --> G["Forecast Surface"]
    F --> H["Evaluation Metrics"]
    D --> I["SQLite via SQLAlchemy"]
    G --> I
    H --> I
    I --> J["FastAPI"]
    I --> K["Streamlit Dashboard"]
```

### End-to-End Pipeline

The system is organized as a strict pipeline: each stage produces a typed artifact the next stage consumes. Nothing downstream ever reads raw market data directly.

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  1 · MARKET DATA        2 · PRICING / IV          3 · SURFACE              │
│  ┌───────────────┐     ┌──────────────────┐    ┌───────────────────────┐    │
│  │ yfinance      │     │ Black-Scholes    │    │ SurfaceBuilder       │    │
│  │ Polygon /     │────▶│ vectorized       │───▶│  · 41×24 moneyness/  │    │
│  │ Alpaca        │     │ pricing + Greeks │    │    expiry grid       │    │
│  │ provider      │     │ IV solver:       │    │  · cubic-spline      │    │
│  │ (abstracted   │     │  Newton-Raphson  │    │    interpolation      │    │
│  │  base class)  │     │  + Brent fallback│    │  · smoothing +       │    │
│  └───────────────┘     └──────────────────┘    │    arbitrage checks  │    │
│         │                                       └──────────┬──────────┘    │
│         ▼                                                   ▼              │
│  ┌───────────────┐                                   ┌──────────────────┐  │
│  │ two-tier      │  raw CSVs: data/raw/             │ [T, E, K] tensor │  │
│  │ cache         │  hot cache: data/cached/ .parquet │ volume (float32) │  │
│  └───────────────┘                                   └────────┬─────────┘  │
└────────────────────────────────────────────────────────────────┼─────────────┘
                                                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  4 · TRAINING                          5 · EVALUATION                       │
│  ┌────────────────────────────┐        ┌──────────────────────────────┐      │
│  │ sliding windows:           │        │ RMSE / MAE (level error)     │      │
│  │  history [T,E,K] → target  │───────▶│ directional skew accuracy    │      │
│  │  next surface [E,K]        │        │ cosine surface similarity    │      │
│  │ Huber loss + smoothness    │        │ metrics persisted per run    │      │
│  │ weight, early stopping     │        └──────────────────────────────┘      │
│  └────────────────────────────┘                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Module Responsibilities

| Module | Path | Responsibility |
|--------|------|----------------|
| Ingestion | `src/ingestion/` | Provider abstraction (YFinance default, Polygon, Alpaca), options-chain snapshots, parquet + raw-CSV caching, backfill pipeline |
| Pricing & IV | `src/pricing/` | Vectorized Black-Scholes pricing, Greeks (delta/gamma/theta/vega/rho), Newton-Raphson IV solver with Brent bracketing fallback, QuantLib cross-checks |
| IV Surface | `src/iv_surface/` | Regular strike/expiry grid construction, cubic-spline interpolation, smoothing, no-arbitrage bounds, `[T,E,K]` tensor store |
| Preprocessing | `src/preprocessing/` | Cleaning, per-surface normalization, regime tagging (level/skew/curvature/slope/shock proxies) |
| Features | `src/features/` | Feature engineering fed alongside raw tensors into models |
| Datasets | `src/datasets/` | PyTorch dataset building: sliding lookback/horizon windows over surface history |
| Models | `src/models/` | Six interchangeable architectures: LSTM, GRU, CNN-LSTM, Transformer, Autoencoder, Conv3D (+ factory) |
| Training | `src/training/` | Trainer loop, Huber + smoothness loss, early stopping, checkpointing, optional MLflow tracking |
| Evaluation | `src/evaluation/` | RMSE/MAE, directional skew accuracy, cosine similarity, backtest utilities; metrics persisted to DB |
| Database | `src/database/` | SQLAlchemy + SQLite: raw chains, surface snapshots, forecasts, run metrics |
| API | `src/api/` | FastAPI app: surfaces, forecasts, `POST /train`, WebSocket forecast stream |
| Visualization | `src/visualization/` | Plotly/matplotlib surface renderers used by dashboard + notebooks |
| Dashboard | `dashboard/` | Streamlit: live chain, current surface, history playback, forecast compare, model performance, regime analysis |
| CLI | `main.py` | Single entrypoint: `init`, `ingest`, `train`, `api`, `dashboard` |

### Data Model

```mermaid
erDiagram
    RAW_CHAIN ||--o{ SURFACE : "inverted via IV engine"
    SURFACE ||--o{ SURFACE_HISTORY : "stacked over time [T,E,K]"
    SURFACE_HISTORY ||--o{ FORECAST : "model predicts next [E,K]"
    TRAINING_RUN ||--o{ METRIC : "RMSE / MAE / skew acc"
    MODEL_CHECKPOINT ||--o{ FORECAST : "produces"
```

- **Surface snapshot** — fixed `24 expiries × 41 strikes` grid of IV values, tagged with ticker + timestamp + axes.
- **Surface history** — stacked snapshots → 3-D tensor; the input to every model.
- **Forecast** — model output grid `[E,K]` for `horizon` days ahead, stored with its run metrics.
- **Run record** — hyperparameters, checkpoint path, and metric set, kept for the dashboard's performance trends.

### Serving Layer

```mermaid
flowchart TB
    DB["SQLite (SQLAlchemy)"]
    subgraph API["FastAPI :8000"]
        E1["GET /surface/current/{ticker}"]
        E2["GET /surface/history/{ticker}"]
        E3["GET /forecast/{ticker}"]
        E4["POST /train"]
        E5["WS /ws/forecast/{ticker}"]
    end
    subgraph UI["Streamlit :8501"]
        P1["Live chain"]
        P2["Current IV surface"]
        P3["History playback"]
        P4["Forecast compare"]
        P5["Model performance"]
        P6["Regime analysis"]
    end
    DB --- API
    DB --- UI
```

- **FastAPI** serves programmatic access + a WebSocket stream for live forecast pushes; Swagger at `/docs`.
- **Streamlit** reads the same database for its six pages; both services are stateless w.r.t. the DB and can run anywhere it lives (SQLite file or `DATABASE_URL`).

### Design Decisions

1. **Vectorized math core** — all pricing/IV/Greeks are NumPy array passes over the whole chain (no per-contract Python loops), keeping a 10k-contract ingest under 10 s.
2. **Fixed surface grid** — canonical moneyness/expiry axes make any two days' surfaces interchangeable tensors, which is what makes sequence models work across time.
3. **Provider & model abstractions** — swap market data vendors or neural architectures via config without touching the pipeline.
4. **Persistence-first** — every stage writes to SQLite, so training, evaluation, and the dashboard all consume auditable artifacts instead of in-memory state.
5. **Offline-reproducible** — a committed sample chain + `scripts/demo_pipeline.py` run the full ingest → surface → train → forecast path with zero network access.

---

## 📊 Streamlit Dashboard (What Each Page Shows)

### 1) Live options chain
- Latest contract rows (strike, bid/ask, volume, OI, IV, Greeks).
- Quick market snapshot (contracts count + median IV).

### 2) Current IV surface
- Interactive 3D surface and 2D heatmap.
- View smile/skew/term-structure shape in one place.

### 3) Historical surface playback
- Animated IV surface evolution over time.
- Great for spotting shock regimes and deformation patterns.

### 4) Forecasted surface
- Latest predicted surface from trained model.
- Term-structure slice compare: predicted vs actual.

### 5) Model performance
- Stored run metrics over time.
- RMSE/MAE trend chart for tracking model quality.

### 6) Regime analysis
- Surface feature panel (level/skew/curvature/slope/shock proxy).
- Cluster-based regime labels and distribution.

---

## ⚙️ Local Setup

### 1) Clone and enter
```bash
git clone https://github.com/Vikas79-gif/Neural-Volatility-Surface-Forecaster.git
cd Neural-Volatility-Surface-Forecaster
```

### 2) Environment + install
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3) Initialize
```bash
python main.py
```

### 4) Pull surface data
```bash
python main.py ingest --ticker SPY
python main.py ingest --ticker SPY --backfill-days 40 --frequency 1D
```

### 5) Train
```bash
python main.py train --ticker SPY --model transformer --lookback 20 --horizon 1 --epochs 30 --batch-size 32
```

### 6) Run services (separate terminals)
```bash
python main.py api
python main.py dashboard
```

---

## 🔌 API Endpoints

- `GET /surface/current/{ticker}`
- `GET /surface/history/{ticker}`
- `GET /forecast/{ticker}`
- `POST /train`
- `WS /ws/forecast/{ticker}`

Swagger:
`http://localhost:8000/docs`

---

## 💸 Data Providers

- Yahoo Finance (`yfinance`)

### Optional integrations
- Polygon
- Alpaca

---

## ✅ Testing

```bash
PYTHONPATH=. pytest -q
```

---


## 🔭 Future Extensions

- Arbitrage-constrained training losses
- Uncertainty-aware forecasts
- Regime-conditioned model ensembles
- Cross-asset transfer learning
- Volatility strategy overlays

---

<div align="center">
Built with focus, curiosity, and quant obsession ⚡
</div>
