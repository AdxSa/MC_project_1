"""Configuration and parameter definitions for Monte Carlo option pricing experiments.

Note: Parts of this module were drafted with AI assistance.
"""

from pathlib import Path
import numpy as np


# Fixed market and option parameters from the project specification
MODEL_PARAMS = {
    "r": 0.05,        # Risk-free interest rate
    "sigma_2": 0.125, # Volatility squared 
    "S_0": 100.0,     # Initial asset price S(0)
    "K": 100.0,       # Strike price
    "T": 1.0,         # Time to maturity
}

# Simulation and benchmark experiment settings
EXPERIMENT_CONFIG = {
    "master_seed": 42, # Random seed for reproducibility for use of np.random.default_rng(seed=master_seed)
    "default_N": 10_000, # number of simulations for each experiment
    "sample_sizes": [1_000, 5_000, 10_000, 50_000], # number of simulations for each experiment
    "n_values": [1, 10, 50, 100], # number of time steps for each experiment
    "barrier_values": [np.inf, 150.0, 125.0],  # np.inf = European call
    "default_m": 10, # number of strata for each experiment
    "strata_counts": [5, 10, 20, 50], # number of strata to compare in stratification sensitivity runs
    "strata_pilot_ratio": 0.1, # ratio of the number of simulations for each experiment for strata calculation
    "num_replications": 30, # number of replications for each experiment
}

# Experiment scope
EXPERIMENT_SCOPE = {
    'CMC' : ['basic',],
    'stratified' : ['strata_counts', 'pilot_ratio'],
    'antithetic' : ['basic'],
    'CV' : ['basic',],    
}

# Output directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
PLOTS_DIR = RESULTS_DIR / "plots"
