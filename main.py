"""Main CLI entry point for Monte Carlo European & Discrete Barrier Call Option Pricing.

Orchestrates benchmark suites defined in `simulation_run/config.py`, saves result
tables (CSV) to `results/tables/`, and generates report figures (PNG) in `results/plots/`.
Supports running all configured studies, a selected subset, plot regeneration only,
or a single custom estimator run via `simulation_run/runner.py`.

Usage examples:
    # Run all studies listed in EXPERIMENT_SCOPE and generate all plots
    python main.py

    # Run selected studies with custom seed and path count
    python main.py --studies no_barrier_study n1_barrier_study --seed 42 --N 10000

    # Regenerate plots from existing CSVs without re-running simulations
    python main.py --plots-only

    # Run benchmarks only (skip plot generation)
    python main.py --no-plots

    # Run a single estimator directly
    python main.py --single Stratified_optimal --n 10 --N 10000 --barrier 135 --m 10
"""

import argparse
import numpy as np

from simulation_run.benchmarks import (
    make_proportional_counts,
    run_barrier_study,
    run_convergence_study,
    run_n1_barrier_study,
    run_no_barrier_study,
    run_replications_study,
    run_strata_study,
)
from simulation_run.config import (
    BENCHMARK_CONFIG,
    EXPERIMENT_CONFIG,
    EXPERIMENT_SCOPE,
    MODEL_PARAMS,
    PLOTS_DIR,
    TABLES_DIR,
)
from simulation_run.runner import run_single_experiment
from simulation_run.visualization import generate_all_plots


def run_study_by_name(study_name, model_params, exp_config, save_results=True):
    """Dispatch a single study from BENCHMARK_CONFIG by its name."""
    if study_name not in BENCHMARK_CONFIG:
        raise ValueError(
            f"Unknown study '{study_name}'. Available: {list(BENCHMARK_CONFIG.keys())}"
        )

    cfg = BENCHMARK_CONFIG[study_name]

    if study_name == "no_barrier_study":
        return run_no_barrier_study(
            model_params, exp_config, cfg["methods"],
            n_list=cfg["n_list"], save_results=save_results, filename=cfg["filename"],
        )
    if study_name == "n1_barrier_study":
        return run_n1_barrier_study(
            model_params, exp_config, cfg["barriers"], cfg["methods"],
            save_results=save_results, filename=cfg["filename"],
        )
    if study_name.startswith("replications_"):
        return run_replications_study(
            model_params, exp_config, cfg["replications"], cfg["methods"],
            n=cfg["n"], barrier=cfg["barrier"], save_results=save_results, filename=cfg["filename"],
        )
    if study_name.startswith("convergence_"):
        return run_convergence_study(
            model_params, exp_config, cfg["N_list"], cfg["methods"],
            n=cfg["n"], barrier=cfg["barrier"], save_results=save_results, filename=cfg["filename"],
        )
    if study_name == "barrier_study":
        return run_barrier_study(
            model_params, exp_config, cfg["barriers"], cfg["methods"],
            n_list=cfg["n_list"], save_results=save_results, filename=cfg["filename"],
        )
    if study_name.startswith("strata_"):
        return run_strata_study(
            model_params, exp_config, cfg["m_scope"], cfg["methods"],
            pilot_ratios=cfg["pilot_ratios"], barriers=cfg["barriers"],
            n=cfg["n"], save_results=save_results, filename=cfg["filename"],
        )

    raise ValueError(f"No runner mapped for study '{study_name}'.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Monte Carlo pricing & variance reduction benchmarks for European and discrete barrier call options."
    )
    parser.add_argument(
        "--studies",
        nargs="+",
        choices=list(BENCHMARK_CONFIG.keys()),
        default=None,
        help="Subset of studies from BENCHMARK_CONFIG to run (default: EXPERIMENT_SCOPE).",
    )
    parser.add_argument("--plots-only", action="store_true", help="Only generate plots from existing CSVs.")
    parser.add_argument("--no-plots", action="store_true", help="Run benchmarks without generating plots.")
    parser.add_argument("--show-titles", action="store_true", help="Render titles on saved PNG plots.")

    # Optional global overrides for reproducibility / quick tests
    parser.add_argument("--seed", type=int, default=None, help="Override master_seed.")
    parser.add_argument("--N", type=int, default=None, help="Override default_N (number of paths).")
    parser.add_argument("--m", type=int, default=None, help="Override default_m (number of strata).")

    # Single-run mode (calls runner.run_single_experiment directly)
    parser.add_argument(
        "--single",
        type=str,
        default=None,
        choices=["CMC", "Antithetic", "Stratified", "Stratified_optimal", "CV_B1", "CV_BS"],
        help="Run a single estimator directly instead of benchmark suites.",
    )
    parser.add_argument("--n", type=int, default=1, help="Time steps n (used with --single).")
    parser.add_argument("--barrier", type=float, default=np.inf, help="Barrier level C (used with --single; default: inf).")

    return parser.parse_args()


def main():
    args = parse_args()

    # Copy global config and apply CLI overrides
    exp_config = dict(EXPERIMENT_CONFIG)
    if args.seed is not None:
        exp_config["master_seed"] = args.seed
    if args.N is not None:
        exp_config["default_N"] = args.N
    if args.m is not None:
        exp_config["default_m"] = args.m

    # Mode 1: Single estimator run
    if args.single is not None:
        rng = np.random.default_rng(exp_config["master_seed"])
        N = exp_config["default_N"]
        m = exp_config["default_m"]
        stratum_counts = make_proportional_counts(N, m) if "Stratified" in args.single else None
        res = run_single_experiment(
            method=args.single,
            model_params=MODEL_PARAMS,
            n=args.n,
            N=N,
            barrier=args.barrier,
            rng=rng,
            ci=exp_config["ci"],
            stratum_counts=stratum_counts,
            pilot_ratio=exp_config["strata_pilot_ratio"],
        )
        print("\n=== Single Experiment Result ===")
        for key, val in res.items():
            print(f"  {key:18s}: {val}")
        return

    # Mode 2: Benchmark suites
    if not args.plots_only:
        studies_to_run = args.studies if args.studies is not None else EXPERIMENT_SCOPE
        print(f"Running {len(studies_to_run)} study(ies) with seed={exp_config['master_seed']}, N={exp_config['default_N']}, m={exp_config['default_m']}")
        for study_name in studies_to_run:
            run_study_by_name(study_name, MODEL_PARAMS, exp_config, save_results=True)

    # Mode 3: Plot generation
    if not args.no_plots:
        generate_all_plots(tables_dir=TABLES_DIR, plots_dir=PLOTS_DIR, show_title=args.show_titles)


if __name__ == "__main__":
    main()
