from pathlib import Path
import numpy as np
import pandas as pd

from simulation_run.config import EXPERIMENT_CONFIG, MODEL_PARAMS, TABLES_DIR
from simulation_run.payoffs import (
    compute_binary_call_BS_price,
    compute_vanilla_call_BS_payoff,
)
from simulation_run.runner import run_single_experiment


REQUIRED_MODEL_KEYS = ("S_0", "K", "r", "sigma_2", "T")
REQUIRED_EXPERIMENT_KEYS = (
    "master_seed",
    "default_N",
    "default_m",
    "strata_pilot_ratio",
)


def validate_config(model_params, experiment_params, extra_exp_keys=()):
    """Verify that all required keys exist in model_params and experiment_params."""
    missing_model = [k for k in REQUIRED_MODEL_KEYS if k not in model_params]
    missing_exp = [
        k for k in (*REQUIRED_EXPERIMENT_KEYS, *extra_exp_keys) if k not in experiment_params
    ]
    if missing_model or missing_exp:
        raise KeyError(
            f"Missing required config keys -> model_params: {missing_model}, "
            f"experiment_params: {missing_exp}"
        )


def make_proportional_counts(N, m):
    """Split N paths as evenly as possible across m equiprobable strata."""
    base = N // m
    remainder = N % m
    return [base + (1 if i < remainder else 0) for i in range(m)]


def add_comparison_metrics(df, group_cols):
    """Add VRF and relative runtime vs. CMC within each comparison group."""
    df = df.copy()
    if "CMC" not in df["method"].values:
        return df

    cmc_baseline = (
        df[df["method"] == "CMC"]
        .groupby(group_cols, dropna=False)[["variance", "runtime_s"]]
        .mean()
        .rename(columns={"variance": "cmc_variance", "runtime_s": "cmc_runtime_s"})
    )
    df = df.join(cmc_baseline, on=group_cols)
    df["vrf"] = df["cmc_variance"] / df["variance"]
    df["rel_runtime"] = df["runtime_s"] / df["cmc_runtime_s"]
    df = df.drop(columns=["cmc_variance", "cmc_runtime_s"])
    return df


def save_dataframe(df, save_dir, filename):
    """Save a DataFrame to CSV in `save_dir / filename` and print confirmation."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    df.to_csv(out_path, index=False)
    print(f"[Saved] {out_path}")
    return out_path


def run_selected_method_scope(
    model_params,
    experiment_params,
    experiment_methods_scope,
    save_results=False,
    save_dir=TABLES_DIR,
    filename="selected_methods.csv",
    n=1,
    N=None,
    barrier=np.inf,
    m=None,
    pilot_ratio=None,
    seed=None,
    verbose=True,
):
    """Run each method in `experiment_methods_scope` once using the same seed.

    Returns:
        dict: Mapping {method_name: stats_dict}.
    """
    validate_config(model_params, experiment_params)

    N = experiment_params["default_N"] if N is None else N
    m = experiment_params["default_m"] if m is None else m
    pilot_ratio = experiment_params["strata_pilot_ratio"] if pilot_ratio is None else pilot_ratio
    seed = experiment_params["master_seed"] if seed is None else seed

    # Filter out CV_BS automatically when barrier is infinite
    active_methods = []
    for method in experiment_methods_scope:
        if method == "CV_BS" and (barrier is None or not np.isfinite(barrier)):
            if verbose:
                print("[Skip] CV_BS requires a finite barrier (skipping for C = inf).")
            continue
        active_methods.append(method)

    prop_counts = make_proportional_counts(N, m)

    results_by_method = {}
    for method in active_methods:
        # All methods in the same scope share the same seed (Common Random Numbers)
        rng = np.random.default_rng(seed)
        res = run_single_experiment(
            method=method,
            model_params=model_params,
            n=n,
            N=N,
            barrier=barrier,
            rng=rng,
            stratum_counts=prop_counts if "Stratified" in method else None,
            pilot_ratio=pilot_ratio,
        )
        res["seed"] = seed if isinstance(seed, int) else int(seed.entropy)
        results_by_method[method] = res

    df = pd.DataFrame(results_by_method.values())
    df = add_comparison_metrics(df, group_cols=["n", "N", "barrier"])

    # Sync derived columns back into the returned dict
    for row in df.to_dict(orient="records"):
        results_by_method[row["method"]] = row

    if save_results:
        save_dataframe(df, save_dir, filename)

    if verbose:
        cols = [c for c in ["method", "n", "N", "barrier", "price", "std_error", "vrf", "time_x_variance", "runtime_s"] if c in df.columns]
        print(f"\n--- run_selected_method_scope (n={n}, N={N}, C={barrier}, m={m}) ---")
        print(df[cols].to_string(index=False))
        print("[Done] run_selected_method_scope completed.\n")

    return results_by_method


def run_convergence_study(
    model_params,
    experiment_params,
    N_list,
    experiment_methods_scope,
    save_results=False,
    save_dir=TABLES_DIR,
    filename="convergence_study.csv",
    n=1,
    barrier=np.inf,
    m=None,
    pilot_ratio=None,
):
    """Run all selected methods across sample sizes in `N_list`."""
    validate_config(model_params, experiment_params)
    seeds = np.random.SeedSequence(experiment_params["master_seed"]).spawn(len(N_list))

    rows = []
    for N, seed in zip(N_list, seeds):
        res_dict = run_selected_method_scope(
            model_params=model_params,
            experiment_params=experiment_params,
            experiment_methods_scope=experiment_methods_scope,
            save_results=False,
            n=n,
            N=N,
            barrier=barrier,
            m=m,
            pilot_ratio=pilot_ratio,
            seed=seed,
            verbose=False,
        )
        rows.extend(res_dict.values())

    df = pd.DataFrame(rows)
    if n == 1:
        S_0, K, r, sigma_2, T = (
            model_params["S_0"], model_params["K"], model_params["r"], model_params["sigma_2"], model_params["T"]
        )
        if barrier is None or not np.isfinite(barrier):
            exact_price = compute_vanilla_call_BS_payoff(S_0, K, r, sigma_2, T)
        elif barrier <= K:
            exact_price = 0.0
        else:
            exact_price = (
                compute_vanilla_call_BS_payoff(S_0, K, r, sigma_2, T)
                - compute_vanilla_call_BS_payoff(S_0, barrier, r, sigma_2, T)
                - (barrier - K) * compute_binary_call_BS_price(S_0, barrier, r, sigma_2, T)
            )
        df["exact_price"] = exact_price
        df["abs_error"] = np.abs(df["price"] - exact_price)

    if save_results:
        save_dataframe(df, save_dir, filename)

    cols = [c for c in ["N", "method", "price", "std_error", "abs_error", "vrf", "time_x_variance", "runtime_s"] if c in df.columns]
    print(f"\n=== Convergence Study (n={n}, C={barrier}, N_list={N_list}) ===")
    print(df[cols].to_string(index=False))
    print("[Done] run_convergence_study completed.\n")

    return df


def run_replications_study(
    model_params,
    experiment_params,
    replications,
    experiment_methods_scope,
    save_results=False,
    save_dir=TABLES_DIR,
    filename="replications_study.csv",
    n=1,
    N=None,
    barrier=np.inf,
    m=None,
    pilot_ratio=None,
):
    """Run `replications` independent trials per method for boxplots and CI coverage.

    Saves raw per-replication rows to CSV (if `save_results=True`) and prints a
    console summary (mean, median, empirical std, mean SE, and CI coverage).
    """
    validate_config(model_params, experiment_params)
    N = experiment_params["default_N"] if N is None else N
    seeds = np.random.SeedSequence(experiment_params["master_seed"]).spawn(replications)

    rows = []
    for rep_idx, seed in enumerate(seeds):
        res_dict = run_selected_method_scope(
            model_params=model_params,
            experiment_params=experiment_params,
            experiment_methods_scope=experiment_methods_scope,
            save_results=False,
            n=n,
            N=N,
            barrier=barrier,
            m=m,
            pilot_ratio=pilot_ratio,
            seed=seed,
            verbose=False,
        )
        for stats in res_dict.values():
            stats["replication"] = rep_idx
            rows.append(stats)

    df = pd.DataFrame(rows)
    exact_price = None
    if n == 1:
        S_0, K, r, sigma_2, T = (
            model_params["S_0"], model_params["K"], model_params["r"], model_params["sigma_2"], model_params["T"]
        )
        if barrier is None or not np.isfinite(barrier):
            exact_price = compute_vanilla_call_BS_payoff(S_0, K, r, sigma_2, T)
        elif barrier <= K:
            exact_price = 0.0
        else:
            exact_price = (
                compute_vanilla_call_BS_payoff(S_0, K, r, sigma_2, T)
                - compute_vanilla_call_BS_payoff(S_0, barrier, r, sigma_2, T)
                - (barrier - K) * compute_binary_call_BS_price(S_0, barrier, r, sigma_2, T)
            )
        df["exact_price"] = exact_price
        df["abs_error"] = np.abs(df["price"] - exact_price)
        df["ci_contains_exact"] = (df["ci_low"] <= exact_price) & (exact_price <= df["ci_high"])

    if save_results:
        save_dataframe(df, save_dir, filename)

    # Print console summary (only raw DataFrame is saved to CSV)
    agg_spec = {
        "mean_price": ("price", "mean"),
        "median_price": ("price", "median"),
        "empirical_std": ("price", "std"),
        "mean_std_error": ("std_error", "mean"),
        "mean_time_x_var": ("time_x_variance", "mean"),
    }
    if exact_price is not None:
        agg_spec["ci_coverage"] = ("ci_contains_exact", "mean")

    summary = df.groupby("method", sort=False).agg(**agg_spec).reset_index()
    print(f"\n=== Replications Study (replications={replications}, n={n}, N={N}, C={barrier}) ===")
    if exact_price is not None:
        print(f"Exact analytical price: {exact_price:.6f}")
    print(summary.to_string(index=False))
    print("[Done] run_replications_study completed.\n")

    return df


def run_barrier_study(
    model_params,
    experiment_params,
    barriers,
    experiment_methods_scope,
    n_list=None,
    save_results=False,
    save_dir=TABLES_DIR,
    filename="barrier_study.csv",
    N=None,
    m=None,
    pilot_ratio=None,
    verbose=True,
):
    """Run selected methods across a grid of `n_list` x `barriers`."""
    validate_config(
        model_params,
        experiment_params,
        extra_exp_keys=("n_values",) if n_list is None else (),
    )
    n_list = experiment_params["n_values"] if n_list is None else n_list
    N = experiment_params["default_N"] if N is None else N

    grid = [(n_val, barrier) for n_val in n_list for barrier in barriers]
    seeds = np.random.SeedSequence(experiment_params["master_seed"]).spawn(len(grid))

    rows = []
    for (n_val, barrier), seed in zip(grid, seeds):
        res_dict = run_selected_method_scope(
            model_params=model_params,
            experiment_params=experiment_params,
            experiment_methods_scope=experiment_methods_scope,
            save_results=False,
            n=n_val,
            N=N,
            barrier=barrier,
            m=m,
            pilot_ratio=pilot_ratio,
            seed=seed,
            verbose=False,
        )
        rows.extend(res_dict.values())

    df = pd.DataFrame(rows)

    if save_results:
        save_dataframe(df, save_dir, filename)

    if verbose:
        cols = [c for c in ["n", "barrier", "method", "price", "std_error", "vrf", "time_x_variance", "runtime_s"] if c in df.columns]
        print(f"\n=== Barrier Study (n_list={n_list}, barriers={barriers}, N={N}) ===")
        print(df[cols].to_string(index=False))
        print("[Done] run_barrier_study completed.\n")

    return df


def run_n1_barrier_study(
    model_params,
    experiment_params,
    barriers,
    experiment_methods_scope,
    save_results=False,
    save_dir=TABLES_DIR,
    filename="n1_barrier_study.csv",
    N=None,
    m=None,
    pilot_ratio=None,
):
    """Special case n = 1: calls `run_barrier_study` and adds exact replicating-portfolio price."""
    df = run_barrier_study(
        model_params=model_params,
        experiment_params=experiment_params,
        barriers=barriers,
        experiment_methods_scope=experiment_methods_scope,
        n_list=[1],
        save_results=False,
        N=N,
        m=m,
        pilot_ratio=pilot_ratio,
        verbose=False,
    )

    S_0, K, r, sigma_2, T = (
        model_params["S_0"], model_params["K"], model_params["r"], model_params["sigma_2"], model_params["T"]
    )
    exact_prices = []
    for b in df["barrier"]:
        if b is None or not np.isfinite(b):
            exact_prices.append(compute_vanilla_call_BS_payoff(S_0, K, r, sigma_2, T))
        elif b <= K:
            exact_prices.append(0.0)
        else:
            # Static replication: 1x LongCall(K) - 1x ShortCall(C) - (C - K)x ShortBinaryCall(C)
            exact_prices.append(
                compute_vanilla_call_BS_payoff(S_0, K, r, sigma_2, T)
                - compute_vanilla_call_BS_payoff(S_0, b, r, sigma_2, T)
                - (b - K) * compute_binary_call_BS_price(S_0, b, r, sigma_2, T)
            )

    df["exact_price"] = exact_prices
    df["abs_error"] = np.abs(df["price"] - df["exact_price"])
    df["ci_contains_exact"] = (df["ci_low"] <= df["exact_price"]) & (df["exact_price"] <= df["ci_high"])

    if save_results:
        save_dataframe(df, save_dir, filename)

    cols = [c for c in ["barrier", "method", "price", "exact_price", "abs_error", "std_error", "ci_contains_exact", "vrf", "time_x_variance"] if c in df.columns]
    print(f"\n=== n = 1 Barrier Study with Replicating Portfolio (barriers={barriers}) ===")
    print(df[cols].to_string(index=False))
    print("[Done] run_n1_barrier_study completed.\n")

    return df


def run_no_barrier_study(
    model_params,
    experiment_params,
    experiment_methods_scope,
    n_list=None,
    save_results=False,
    save_dir=TABLES_DIR,
    filename="no_barrier_study.csv",
    N=None,
    m=None,
    pilot_ratio=None,
):
    """Special case C = inf (European call): calls `run_barrier_study` and adds exact BS price."""
    n_list = [1] if n_list is None else n_list
    df = run_barrier_study(
        model_params=model_params,
        experiment_params=experiment_params,
        barriers=[np.inf],
        experiment_methods_scope=experiment_methods_scope,
        n_list=n_list,
        save_results=False,
        N=N,
        m=m,
        pilot_ratio=pilot_ratio,
        verbose=False,
    )

    bs_price = compute_vanilla_call_BS_payoff(
        model_params["S_0"],
        model_params["K"],
        model_params["r"],
        model_params["sigma_2"],
        model_params["T"],
    )
    df["exact_price"] = bs_price
    df["abs_error"] = np.abs(df["price"] - bs_price)
    df["ci_contains_exact"] = (df["ci_low"] <= bs_price) & (bs_price <= df["ci_high"])

    if save_results:
        save_dataframe(df, save_dir, filename)

    cols = [c for c in ["n", "method", "price", "exact_price", "abs_error", "std_error", "ci_contains_exact", "vrf", "time_x_variance"] if c in df.columns]
    print(f"\n=== No-Barrier (European Call) Study (n_list={n_list}, Exact BS={bs_price:.6f}) ===")
    print(df[cols].to_string(index=False))
    print("[Done] run_no_barrier_study completed.\n")

    return df


def run_strata_study(
    model_params,
    experiment_params,
    m_scope,
    experiment_methods_scope=None,
    pilot_ratios=None,
    barriers=None,
    n=1,
    N=None,
    save_results=False,
    save_dir=TABLES_DIR,
    filename="strata_study.csv",
):
    """Sweep strata counts `m_scope` and `pilot_ratios` across `barriers`.

    Records `stratum_counts` in each row so Neyman ring reallocations can be
    plotted directly from the saved CSV.
    """
    validate_config(
        model_params,
        experiment_params,
        extra_exp_keys=("barrier_values",) if barriers is None else (),
    )
    if experiment_methods_scope is None:
        experiment_methods_scope = ["CMC", "Stratified", "Stratified_optimal"]
    if pilot_ratios is None:
        pilot_ratios = [0.05, 0.1, 0.2]
    if barriers is None:
        barriers = experiment_params["barrier_values"]
    N = experiment_params["default_N"] if N is None else N

    # Build task list: CMC once per barrier; Stratified once per (barrier, m);
    # Stratified_optimal once per (barrier, m, pilot_ratio)
    tasks = []
    for barrier in barriers:
        if "CMC" in experiment_methods_scope:
            tasks.append((barrier, "CMC", 0, None))
        for m in m_scope:
            if "Stratified" in experiment_methods_scope:
                tasks.append((barrier, "Stratified", m, None))
            if "Stratified_optimal" in experiment_methods_scope:
                for p_ratio in pilot_ratios:
                    tasks.append((barrier, "Stratified_optimal", m, p_ratio))

    seeds = np.random.SeedSequence(experiment_params["master_seed"]).spawn(len(tasks))

    rows = []
    for (barrier, method, m, p_ratio), seed in zip(tasks, seeds):
        rng = np.random.default_rng(seed)
        prop_counts = make_proportional_counts(N, m) if m > 0 else None
        res = run_single_experiment(
            method=method,
            model_params=model_params,
            n=n,
            N=N,
            barrier=barrier,
            rng=rng,
            stratum_counts=prop_counts,
            pilot_ratio=p_ratio if p_ratio is not None else experiment_params["strata_pilot_ratio"],
        )
        rows.append(res)

    df = pd.DataFrame(rows)
    df = add_comparison_metrics(df, group_cols=["barrier"])

    if save_results:
        save_dataframe(df, save_dir, filename)

    cols = [c for c in ["barrier", "method", "m", "pilot_ratio", "pilot_N", "price", "std_error", "vrf", "time_x_variance"] if c in df.columns]
    print(f"\n=== Strata Study (n={n}, N={N}, m_scope={m_scope}, pilot_ratios={pilot_ratios}) ===")
    print(df[cols].to_string(index=False))
    print("[Done] run_strata_study completed.\n")

    return df


if __name__ == "__main__":
    from simulation_run.config import BENCHMARK_CONFIG

    cfg = BENCHMARK_CONFIG["no_barrier_study"]
    run_no_barrier_study(MODEL_PARAMS, EXPERIMENT_CONFIG, cfg["methods"], n_list=cfg["n_list"], save_results=True, filename=cfg["filename"])

    cfg = BENCHMARK_CONFIG["n1_barrier_study"]
    run_n1_barrier_study(MODEL_PARAMS, EXPERIMENT_CONFIG, cfg["barriers"], cfg["methods"], save_results=True, filename=cfg["filename"])

    cfg = BENCHMARK_CONFIG["convergence_no_barrier"]
    run_convergence_study(MODEL_PARAMS, EXPERIMENT_CONFIG, cfg["N_list"], cfg["methods"], n=cfg["n"], barrier=cfg["barrier"], save_results=True, filename=cfg["filename"])

    cfg = BENCHMARK_CONFIG["replications_no_barrier"]
    run_replications_study(MODEL_PARAMS, EXPERIMENT_CONFIG, cfg["replications"], cfg["methods"], n=cfg["n"], barrier=cfg["barrier"], save_results=True, filename=cfg["filename"])

    cfg = BENCHMARK_CONFIG["barrier_study"]
    run_barrier_study(MODEL_PARAMS, EXPERIMENT_CONFIG, cfg["barriers"], cfg["methods"], n_list=cfg["n_list"], save_results=True, filename=cfg["filename"])

    cfg = BENCHMARK_CONFIG["strata_no_barrier"]
    run_strata_study(MODEL_PARAMS, EXPERIMENT_CONFIG, cfg["m_scope"], cfg["methods"], pilot_ratios=cfg["pilot_ratios"], barriers=cfg["barriers"], n=cfg["n"], save_results=True, filename=cfg["filename"])
