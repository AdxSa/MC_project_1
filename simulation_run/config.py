from pathlib import Path
import numpy as np


# 1. Fixed market and option parameters from the project specification
MODEL_PARAMS = {
    "r": 0.05,        # Risk-free interest rate
    "sigma_2": 0.125, # Volatility squared (mu* = r - sigma^2 / 2 = -0.0125)
    "S_0": 100.0,     # Initial asset price S(0)
    "K": 100.0,       # Strike price
    "T": 1.0,         # Time to maturity
}

# 2. Global defaults shared across runner.py and all benchmark studies
EXPERIMENT_CONFIG = {
    "master_seed": 42,
    "default_N": 100_000_0,
    "default_m": 10,
    "strata_pilot_ratio": 0.1,
    "ci": 0.95,
}

# 3. Study-specific benchmark configurations
BENCHMARK_CONFIG = {
    # --- Section 2: European vanilla call (C = inf) ---
    "no_barrier_study": {
        "n_list": [1],
        "methods": ["CMC", "Antithetic", "CV_B1", "Stratified", "Stratified_optimal"],
        "filename": "no_barrier_study.csv",
    },
    "replications_no_barrier": {
        "n": 1,
        "barrier": np.inf,
        "replications": 30,
        "methods": ["CMC", "Antithetic", "CV_B1", "Stratified", "Stratified_optimal"],
        "filename": "replications_no_barrier.csv",
    },
    "convergence_no_barrier": {
        "n": 1,
        "barrier": np.inf,
        "N_list": [1_000, 10_000, 100_000, 100_000_0],
        "methods": ["CMC", "Antithetic", "CV_B1", "Stratified", "Stratified_optimal"],
        "filename": "convergence_no_barrier.csv",
    },
    "strata_no_barrier": {
        "n": 1,
        "barriers": [np.inf],
        "m_scope": [5, 10, 20, 50],
        "pilot_ratios": [0.05, 0.1, 0.2],
        "methods": ["CMC", "Stratified", "Stratified_optimal"],
        "filename": "strata_no_barrier.csv",
    },

    # --- Section 3: Discrete barrier up-and-out call (C < inf) ---
    "n1_barrier_study": {
        "barriers": [135.0, 170.0],
        "methods": ["CMC", "Antithetic", "CV_B1", "Stratified", "Stratified_optimal", "CV_BS"],
        "filename": "n1_barrier_study.csv",
    },
    "replications_n1_barrier": {
        "n": 1,
        "barrier": 135.0,
        "replications": 30,
        "methods": ["CMC", "Antithetic", "CV_B1", "Stratified", "Stratified_optimal", "CV_BS"],
        "filename": "replications_n1_barrier.csv",
    },
    "convergence_n1_barrier": {
        "n": 1,
        "barrier": 135.0,
        "N_list": [1_000, 10_000, 100_000, 1_000_000],
        "methods": ["CMC", "Antithetic", "CV_B1", "Stratified", "Stratified_optimal", "CV_BS"],
        "filename": "convergence_n1_barrier.csv",
    },
    "barrier_study": {
        "n_list": [1, 10, 50, 100, 252],
        "barriers": [135.0, 170.0],
        "methods": ["CMC", "Stratified", "Stratified_optimal"],
        "filename": "barrier_study.csv",
    },
    "strata_barrier": {
        "n": 10,
        "barriers": [135.0, 170.0],
        "m_scope": [5, 10, 20, 50],
        "pilot_ratios": [0.05, 0.1, 0.2],
        "methods": ["CMC", "Stratified", "Stratified_optimal"],
        "filename": "strata_barrier.csv",
    },
}

# 4. Ordered list of studies to execute by default (toggle entries to run a subset)
EXPERIMENT_SCOPE = [
    "no_barrier_study",
    "replications_no_barrier",
    "convergence_no_barrier",
    "strata_no_barrier",
    "n1_barrier_study",
    "replications_n1_barrier",
    "convergence_n1_barrier",
    "barrier_study",
    "strata_barrier",
]

# 5. Output directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
PLOTS_DIR = RESULTS_DIR / "plots"
