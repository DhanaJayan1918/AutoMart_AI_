<div align="center">

#  AutoMart AI

### Autonomous Retail Intelligence — ML Models + AI Agents + Real-Time Dashboard

**Turn raw POS data into next-day forecasts, customer segments, restock alerts, and AI-generated marketing strategy — automatically.**

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

[Overview](#-overview) • [Architecture](#-architecture) • [Features](#-features) • [Tech Stack](#-tech-stack) • [Quick Start](#-quick-start) • [API Reference](#-api-reference) • [Roadmap](#-roadmap)

</div>

---

##  Overview

Most supermarkets sit on years of transaction data and use **none of it**. Decisions on restocking, pricing, and marketing are made on gut feeling, not signal.

**AutoMart AI** closes that gap. It's a full-stack retail intelligence platform that pipes raw sales data through four specialized ML models, wraps each one in an **autonomous agent** that translates numbers into plain-English business decisions, and serves it all through a fast, modern React dashboard — built for store managers who don't write SQL.

> Built for **[Hackathon Name]** — a production-shaped reference implementation of agent-augmented retail analytics, not a notebook demo.

### The Problem

| Pain Point | Without AutoMart AI | With AutoMart AI |
|---|---|---|
| Stockouts & overstock | Manual, reactive restocking | Automated low-stock alerts + restock quantities |
| Customer targeting | One-size-fits-all promotions | ML-driven High/Medium/Low value segments |
| Demand planning | Guesswork, spreadsheets | LSTM next-day sales forecast |
| Cross-selling | Missed bundle opportunities | Apriori-mined product associations with lift scoring |
| Marketing strategy | Generic campaigns | LLM-generated, segment-specific strategy (Gemini) |

---

## Architecture

AutoMart AI is split into two decoupled halves: a **Python ML/agent core** and a **React presentation layer**, connected by a **FastAPI** service boundary. This replaces the original Streamlit prototype with a real client–server architecture suited for production deployment and a polished judge-facing demo.

```
┌──────────────────────────────────────────────────────────────────────┐
│                         DATA LAYER                                   │
│   supermarket_dummy_data.csv      transaction_dataset.csv            │
└───────────────┬────────────────────────────┬─────────────────────────┘
                │                            │
                ▼                            ▼
   utils/preprocessing.py          models/apriori_model.py
   (clean, validate, engineer)     (basket → association rules)
                │                            │
                ▼                            │
        Enriched DataFrame                   │
   ┌────────────┼────────────┐               │
   ▼            ▼            ▼               │
kmeans_model  lstm_pytorch  (raw df)          │
   │            │            │               │
   ▼            ▼            ▼               ▼
customer_   (forecast)  inventory_  recommendation_
 agent.py                agent.py    agent.py    profit_agent.py
   │            │            │               │           │
   └────────────┴─────┬──────┴───────────────┴───────────┘
                       ▼
            ┌─────────────────────┐
            │   FastAPI Backend    │   ← NEW: REST API layer
            │   (api/main.py)      │     replaces Streamlit's
            └──────────┬──────────┘     in-process calls
                       │  JSON over HTTP
                       ▼
            ┌─────────────────────┐
            │   React Dashboard     │   ← NEW: replaces app/dashboard.py
            │  (Vite + TS + Recharts)│
            └─────────────────────┘
```

**Why the change from Streamlit → React?**

Streamlit called the Python agent functions directly, in-process — fine for a prototype, but it couples UI and ML logic into a single process and can't be embedded, white-labeled, or scaled independently of the model layer. Moving to React means:

- The **frontend and ML backend deploy and scale independently**
- The same agents can power **other clients** (mobile app, POS integration, Slack bot) through the same API
- **Full design control** — custom charts, animations, and a UI that doesn't look like every other Streamlit demo at the hackathon
- A real **API contract** (`/api/...` routes) that's documented, testable, and reusable

>  **Status:** The React + FastAPI architecture below is the **target design** for this build. See [Migration Status](#-migration-status) for what's implemented vs. planned.

---

##  Features

###  Sales & Inventory Dashboard
- Live sales trend visualization with 7-day / 30-day rolling averages
- One-click LSTM next-day sales forecast with confidence context
- Top profitable products, ranked
- Low-stock alerts with auto-calculated restock quantities
- Festival/seasonal demand spike detection

###  Customer Intelligence
- K-Means segmentation into **High / Medium / Low Value** tiers
- Per-segment profile: average spend, quantity, profit contribution
- AI-generated marketing strategy per segment (Google Gemini via LangChain), with deterministic rule-based fallback when no API key is configured — the system **never breaks** without an LLM key

### 🔗 Smart Recommendations
- Apriori-mined association rules (support / confidence / lift)
- "Customers who buy X also buy Y" bundle suggestions
- Per-product recommendation lookup
- Auto-generated, data-driven insights (not hardcoded strings) — e.g. a top recommended product is automatically surfaced for bundle-deal placement

###  Profit Analysis
- Product-level and store-level profit/loss breakdown
- Automatic flagging of loss-making SKUs
- Plain-language insights generated from the numbers

###  Autonomous Agents
Every model output passes through an **agent layer** that adds business judgment on top of raw ML — the same separation of concerns used in real production ML systems:

```
Model           → produces numbers (clusters, rules, predictions)
Agent           → interprets numbers → "what should the manager do?"
Dashboard / API → presents the agent's decision, not raw output
```

---

##  Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Frontend** | **React 18** (Vite, TypeScript) | Component-based, fast HMR dashboard UI |
| **Frontend Charts** | **Recharts** / **Plotly.js** | Sales trends, segment pies, profit bars |
| **Frontend Styling** | **Tailwind CSS** | Utility-first, consistent design system |
| **API Layer** | **FastAPI** | Async REST API exposing agents to React |
| **API Server** | **Uvicorn** | ASGI server for FastAPI |
| **Data Processing** | **pandas**, **numpy** | Loading, cleaning, feature engineering |
| **Clustering** | **scikit-learn** (`KMeans`, `StandardScaler`) | Customer segmentation |
| **Association Mining** | **mlxtend** (`apriori`, `association_rules`) | Product bundle recommendations |
| **Forecasting** | **PyTorch** (`nn.LSTM`) | Next-day sales prediction |
| **Agent Reasoning** | **LangChain** + **Google Gemini** (`gemini-1.5-flash`) | LLM-powered marketing insight generation |
| **Language** | **Python 3.12** | ML/agent/API core |
| **Deployment** | **Vercel/Netlify** (frontend) + **Render/Railway** (API) | Independent, scalable deploys |

> Replaced from the original prototype: ~~Streamlit~~ → **React**, ~~in-process function calls~~ → **FastAPI REST API**.

---

<<<<<<< HEAD

---

## 🚀 MLOps Lifecycle (Production AI Pipeline)

To move beyond a hackathon prototype, AutoMart AI follows a complete **MLOps lifecycle** that automates model development, deployment, monitoring, and continuous improvement.

```
Data Sources
      │
      ▼
Data Validation (Great Expectations)
      │
      ▼
Feature Engineering
      │
      ▼
Model Training
(scikit-learn / PyTorch)
      │
      ▼
MLflow Experiment Tracking & Model Registry
      │
      ▼
CI Pipeline (GitHub Actions)
- Code Quality
- Unit Tests
- Model Validation
      │
      ▼
CD Pipeline
- Docker Build
- FastAPI Deployment
- React Deployment
      │
      ▼
Production Inference
      │
      ▼
Monitoring
- API Monitoring
- Data Drift
- Model Drift
- Prediction Quality
      │
      ▼
Airflow Scheduled Retraining
      │
      ▼
Continuous Training (CT)
      │
      ▼
Updated Model Registry
```

### MLOps Components

| Stage | Tools |
|---|---|
| Version Control | Git, GitHub |
| CI | GitHub Actions |
| Workflow Orchestration | Apache Airflow |
| Experiment Tracking | MLflow |
| Model Registry | MLflow Registry |
| Containerization | Docker |
| Backend Deployment | FastAPI + Uvicorn |
| Frontend Deployment | Vercel / Netlify |
| Monitoring | Evidently AI, Prometheus, Grafana |
| Drift Detection | Evidently AI |
| Continuous Training (CT) | Airflow Scheduled Pipelines |
| Continuous Deployment (CD) | GitHub Actions + Docker |

### Continuous Integration (CI)

Every commit automatically:
- Runs linting and formatting checks
- Executes unit and integration tests
- Validates datasets
- Performs model evaluation
- Builds Docker images

### Continuous Deployment (CD)

After successful CI:
- Backend containers are deployed automatically.
- React frontend is deployed independently.
- MLflow Registry promotes approved models to production.

### Continuous Training (CT)

Rather than keeping one static model, the system continuously learns.

Scheduled retraining pipelines (Apache Airflow) periodically:
- Collect newly generated sales data
- Rebuild features
- Retrain ML models
- Compare new vs. production performance
- Register improved models in MLflow
- Deploy only if performance improves

### Model Monitoring & Drift Detection

Production models are continuously monitored for:
- Data Drift
- Concept / Model Drift
- Prediction Confidence
- Forecast Accuracy
- API Latency
- Model Performance

When significant drift is detected, Airflow automatically triggers the retraining pipeline, ensuring AutoMart AI remains accurate as customer behaviour changes over time.


=======
>>>>>>> 3ee7b97d819a8fcfed35db3de573531039c47dc8
##  Project Structure

```
AutoMart-AI/
│
├── data/
│   ├── supermarket_dummy_data.csv      # Main sales dataset
│   └── transaction_dataset.csv         # Basket-level transactions
│
├── utils/
│   └── preprocessing.py                # Load → validate → engineer features
│
├── models/                             # Pure ML — no business logic
│   ├── kmeans_model.py                 # Customer segmentation
│   ├── apriori_model.py                # Association rule mining
│   ├── lstm_pytorch.py                 # Sales forecasting (PyTorch)
│   └── saved/                          # Pretrained LSTM weights + scaler
│
├── agents/                             # Business logic on top of models
│   ├── customer_agent.py               # Segments + AI/rule-based marketing insights
│   ├── inventory_agent.py              # Demand, stock, restock, festival insights
│   ├── profit_agent.py                 # Profit/loss analysis
│   └── recommendation_agent.py         # Cross-sell + bundle insights
│
├── api/                                 #  FastAPI backend (replaces app/dashboard.py)
│   ├── main.py                          # FastAPI app, route registration, CORS
│   └── routes/
│       ├── inventory.py                 # /api/inventory
│       ├── customers.py                 # /api/customers
│       ├── profit.py                    # /api/profit
│       ├── recommendations.py           # /api/recommendations
│       └── forecast.py                  # /api/forecast
│
├── frontend/                            #  React dashboard (replaces Streamlit app)
│   ├── src/
│   │   ├── pages/
│   │   │   ├── SalesInventory.tsx
│   │   │   ├── CustomersRecommendations.tsx
│   │   │   └── Forecasting.tsx
│   │   ├── components/                  # Charts, cards, tables, insight pills
│   │   ├── api/                         # Typed API client (fetch/axios wrappers)
│   │   └── App.tsx
│   ├── package.json
│   └── vite.config.ts
│
├── main.py                              # CLI pipeline runner (still supported)
├── requirements.txt                     # Python dependencies (ML + API)
└── README.md
```

---

##  Quick Start

### Prerequisites
- Python 3.12+
- Node.js 18+ and npm/yarn
- (Optional) A Google Gemini API key for AI-generated insights

### 1. Clone the repository
```bash
git clone https://github.com/your-username/AutoMart-AI.git
cd AutoMart-AI
```

### 2. Backend setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Optional — enables AI-generated marketing insights
export GEMINI_API_KEY="your-api-key-here"

# Start the API server
uvicorn api.main:app --reload --port 8000
```
API will be live at `http://localhost:8000` (interactive docs at `http://localhost:8000/docs`).

### 3. Frontend setup
```bash
cd frontend
npm install
npm run dev
```
Dashboard will be live at `http://localhost:5173`.

### 4. (Alternative) Run the CLI pipeline
For a quick terminal-only run of the full ML pipeline without the web stack:
```bash
python main.py                 # full pipeline
python main.py --skip-lstm     # faster, skips training
python main.py --export        # saves results to outputs/*.csv
```

---

## API Reference

The FastAPI backend exposes the agent layer as REST endpoints, replacing Streamlit's direct in-process calls.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service + model health check |
| `GET` | `/api/summary` | Dataset overview (rows, products, customers, date range) |
| `GET` | `/api/forecast` | LSTM next-day sales prediction |
| `GET` | `/api/customers/segments` | K-Means customer segments + cluster summary |
| `GET` | `/api/customers/insights` | AI/rule-based marketing insights per segment |
| `GET` | `/api/inventory` | Demand, low-stock alerts, restock suggestions |
| `GET` | `/api/inventory/festival` | Festival/seasonal demand spikes |
| `GET` | `/api/profit` | Profit by product, store total, loss-making SKUs |
| `GET` | `/api/recommendations` | Top Apriori association rules |
| `GET` | `/api/recommendations/{product}` | Bundle suggestions for a specific product |

All endpoints return JSON; errors follow a consistent `{ "detail": "..." }` shape so the React client can render fallback states gracefully — mirroring the `try/except` error isolation already used in `main.py`.

---

##  Migration Status

This repo is mid-migration from the original Streamlit prototype to the React + FastAPI architecture described above.

| Component | Status |
|---|---|
| ML models (`models/`) | ✅ Unchanged, production-ready |
| Agents (`agents/`) | ✅ Unchanged, production-ready |
| Preprocessing (`utils/`) | ✅ Unchanged, production-ready |
| CLI runner (`main.py`) | ✅ Working |
| FastAPI backend (`api/`) | 🔜 Planned |
| React frontend (`frontend/`) | 🔜 Planned |
| ~~Streamlit dashboard~~ (`app/dashboard.py`) | 🗑️ Being retired |

> The ML core was deliberately built decoupled from the UI from day one (`models/` vs `agents/` vs `app/`), which is what makes this swap to a different frontend a wiring change, not a rewrite.

---

## 🧠 Key Design Decisions

- **Models vs. Agents separation** — models are pure ML with no business logic; agents add interpretation. This is what let us swap the entire frontend without touching a single model.
- **Single preprocessing pass** — `preprocess_data()` runs once; every model/agent/route shares the same enriched DataFrame.
- **Graceful AI degradation** — the Customer Agent tries Gemini first, always falls back to deterministic rules. The product works identically in a demo with no API keys configured.
- **Error isolation** — every pipeline step (CLI and API) is independently try/except-wrapped so one failing model doesn't take down the whole system.
- **API-first backend** — the FastAPI layer is the single source of truth for both the React dashboard and any future client (mobile, Slack bot, POS plugin).

---

## 🗺️ Roadmap

- [ ] Ship FastAPI backend wrapping all four agents
- [ ] Ship React dashboard (Vite + TS + Tailwind + Recharts) at parity with the old Streamlit UI
- [ ] WebSocket or polling-based live refresh for the forecast page
- [ ] Auth + multi-store support (multi-tenant)
- [ ] Dockerize backend + frontend for one-command demo deploy
- [ ] Push the LSTM to onnxruntime for faster in-browser-adjacent inference

---

## 👥 Team & Acknowledgements

Built for **[Hackathon Name]**, [Date/Year].

| Pillar | Description |
|---|---|
| **ML Models** | Train on historical sales data to surface patterns, segments, and forecasts |
| **Intelligent Agents** | Wrap models with business logic to produce human-readable, actionable insights |
| **React Dashboard** | A fast, modern SPA presenting all outputs visually for non-technical managers |

---

<div align="center">

*Built with Python, PyTorch, FastAPI, and React.*

</div>
