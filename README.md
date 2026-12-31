# Variance Reduction Methods in Monte Carlo Simulations

Monte Carlo pricing and variance reduction benchmarks for European vanilla call options ($C = \infty$) and discrete up-and-out barrier call options ($C < \infty$) under the Black–Scholes model.

Implemented estimators:
- **Crude Monte Carlo (`CMC`)**
- **Antithetic Variables (`Antithetic`)**
- **Control Variates (`CV_B1`, `CV_BS`)**
- **Stratified Sampling** — proportional (`Stratified`) and Neyman optimal allocation (`Stratified_optimal`)

---

## Repository Structure

```text
.
├── main.py                      # CLI entry point (AI-assisted)
├── requirements.txt             # Python dependencies
├── Monte_Carlo_project1.pdf     # Final project report
├── test.ipynb                   # Initial exploratory prototype
├── simulation_run/
│   ├── __init__.py
│   ├── config.py                # Model & benchmark configurations (AI-assisted)
│   ├── generate_process.py      # Standard, antithetic, and stratified Brownian/GBM path generators
│   ├── payoffs.py               # Discounted call/barrier payoffs & Black–Scholes analytical formulas
│   ├── estimators.py            # CMC, Antithetic, Control Variate, Stratified & Neyman allocation
│   ├── runner.py                # Single-experiment runner with timing and CI calculation
│   ├── benchmarks.py            # Multi-parameter benchmark suites & CSV export (AI-assisted)
│   └── visualization.py         # Matplotlib figure generators from CSV tables (AI-assisted)
└── results/                     # Created automatically on run (CSVs & PNGs not committed)
    ├── tables/
    └── plots/
```

> **AI Assistance Disclosure:** Modules marked `(AI-assisted)` above (`config.py`, `benchmarks.py`, `visualization.py`, `main.py`, and this `README.md`) were drafted with AI assistance. Core simulation and estimator logic (`generate_process.py`, `payoffs.py`, `estimators.py`, `runner.py`) was implemented by the author. Comments and all repository documentation drafted with AI assistance.

---

## Setup

Python 3.10+ is recommended. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running Instructions

All experiments are reproducible using the fixed root seed (`master_seed = 42` in `simulation_run/config.py`). Generated tables (`.csv`) and figures (`.png`) are written automatically to `results/tables/` and `results/plots/`.

### 1. Run all benchmarks and generate all plots
```bash
python main.py
```

### 2. Run selected studies with custom parameters
```bash
python main.py --studies no_barrier_study n1_barrier_study --seed 42 --N 10000
```
Available studies: `no_barrier_study`, `replications_no_barrier`, `convergence_no_barrier`, `strata_no_barrier`, `n1_barrier_study`, `replications_n1_barrier`, `convergence_n1_barrier`, `barrier_study`, `strata_barrier`.

### 3. Regenerate plots from existing CSVs (without re-running simulations)
```bash
python main.py --plots-only
```
*(Add `--show-titles` to render titles directly on PNGs; omitted by default for LaTeX captions.)*

### 4. Run a single estimator directly
```bash
python main.py --single Stratified_optimal --n 10 --N 10000 --barrier 135 --m 10 --seed 42
```

> **Note:** Absolute runtimes (`runtime_s`) and `Runtime × Variance` values depend on CPU hardware and may vary slightly across machines.
