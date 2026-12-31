from simulation_run.generate_process import *
from simulation_run.payoffs import *
from simulation_run.estimators import *
import numpy as np
from scipy.stats import norm
import time

def run_single_experiment(method, model_params, n, N, barrier, rng, ci=0.95, stratum_counts=None, pilot_ratio=0.1, pilot_stratum_counts=None, c=None):
    """
    Run a single Monte Carlo option pricing experiment for a selected estimator.

    Parameters:
    method (str): Estimator name ('CMC', 'Antithetic', 'Stratified', 'Stratified_optimal', 'CV_B1', 'CV_BS').
    model_params (dict): Market and option parameters ('S_0', 'K', 'r', 'sigma_2', 'T').
    n (int): Number of discrete monitoring time steps.
    N (int): Number of simulated paths.
    barrier (float): Upper knock-out barrier level C (np.inf for a vanilla European call).
    rng (np.random.Generator): Random number generator for reproducibility.
    ci (float, optional): Two-sided confidence interval level (default: 0.95).
    stratum_counts (list, optional): Sample counts per stratum for stratified methods.
    pilot_ratio (float, optional): Fraction of N used for the pilot run in 'Stratified_optimal'.
    pilot_stratum_counts (list, optional): Explicit pilot counts per stratum (overrides pilot_ratio).
    c (float, optional): Fixed control variate coefficient (estimated from sample if None).

    Returns:
    dict: Summary statistics including estimated price, variance, std_error, CI bounds, runtime_s,
          time_x_variance, and stratification metadata.
    """

    # count the time for future time comparison
    time_count_start = time.perf_counter()

    possible_methods = ['CMC', 'Antithetic', 'Stratified', 'Stratified_optimal', 'CV_B1', 'CV_BS']
    # Verify that the method is valid, else raise an error
    if method not in possible_methods:
        raise ValueError(f"Invalid method: {method}")
    
    # Extract model parameters
    S_0 = model_params["S_0"]
    K = model_params["K"]
    r = model_params["r"]
    sigma_2 = model_params["sigma_2"]
    T = model_params["T"]

    # Generate Brownian motion paths
    if method == 'Stratified':
        if stratum_counts is None:
            raise ValueError(f"Invalid method use: {method} with not stratum specified")   
        brownian_paths = generate_stratified_brownian_paths(T, n, stratum_counts, rng)

    elif method == "Stratified_optimal":
        # run pilot simulation, if not pilot_stratum_counts provided, assume proportional as a pilot
        if pilot_stratum_counts is None:
            if stratum_counts is None:
                raise ValueError(f"Invalid method use: {method} not stratum or pilot_stratum specified")   
            m = len(stratum_counts)
            pilot_per_stratum = max(2, int(N * pilot_ratio) // m)
            pilot_stratum_counts = [pilot_per_stratum] * m
        brownian_paths_pilot = generate_stratified_brownian_paths(T, n, pilot_stratum_counts, rng) 
        stock_price_paths_pilot = get_stock_price_paths(S_0, r, sigma_2, T, brownian_paths_pilot)
        discounted_payoffs_pilot = compute_discounted_payoff_vector_from_paths(stock_price_paths_pilot, K, r, T, barrier)

        stratum_counts = generate_optimal_stratum_allocation(discounted_payoffs_pilot, pilot_stratum_counts, N)
        # generate paths with optimized stratums
        brownian_paths = generate_stratified_brownian_paths(T, n, stratum_counts, rng)
    elif method == 'Antithetic':
        brownian_paths = generate_brownian_paths(T, n, N, rng, antithetic=True)

    else:
        brownian_paths = generate_brownian_paths(T, n, N, rng)


    # Generate stock price paths
    stock_price_paths = get_stock_price_paths(S_0, r, sigma_2, T, brownian_paths)


    # Compute discounted payoffs
    discounted_payoffs = compute_discounted_payoff_vector_from_paths(stock_price_paths, K, r, T, barrier)


    # Estimate option price and variance based on the specified method  
    if method == 'CMC': 
        option_price_estimate, variance_estimate = estimate_CMC(discounted_payoffs) 

    elif method == 'Antithetic':
        option_price_estimate, variance_estimate = estimate_antithetic(discounted_payoffs)
    
    elif method == 'Stratified' or method == 'Stratified_optimal':
        option_price_estimate, variance_estimate = estimate_stratified(discounted_payoffs, stratum_counts)
    
    elif method == 'CV_B1':
        control_variate_values = brownian_paths[-1]  # Use the terminal Brownian motion values as control variates
        expected_control_variate = 0.0  # Expected value of the Brownian motion at any time is 0
        option_price_estimate, variance_estimate = estimate_control_variate(discounted_payoffs, control_variate_values, expected_control_variate, c=c)
    
    elif method == "CV_BS":
        if barrier is None or not np.isfinite(barrier):
            raise ValueError(f"Invalid method use: {method} with infinite barrier")
        control_variate_values = compute_discounted_payoff_vector_from_paths(stock_price_paths, K, r, T, barrier=None)
        expected_control_variate = compute_vanilla_call_BS_payoff(S_0, K, r, sigma_2, T)
        option_price_estimate, variance_estimate = estimate_control_variate(discounted_payoffs, control_variate_values, expected_control_variate, c=c)

    # count the time for future time comparison
    time_count_end = time.perf_counter()

    # Gather all interesting params in single dictionary
    std_error = np.sqrt(variance_estimate)
    ci_quantile = norm.ppf(0.5 + ci / 2)
    runtime_s = time_count_end - time_count_start
    is_stratified = method in ('Stratified', 'Stratified_optimal')
    results = {
        "method": method,
        "n": n,
        "N": N,
        "barrier": barrier,
        "m": len(stratum_counts) if is_stratified and stratum_counts is not None else 0,
        "pilot_ratio": pilot_ratio if method == "Stratified_optimal" else None,
        "pilot_N": sum(pilot_stratum_counts) if method == "Stratified_optimal" else None,
        "stratum_counts": [int(x) for x in stratum_counts] if is_stratified and stratum_counts is not None else None,
        "price": float(option_price_estimate),
        "variance": float(variance_estimate),
        "std_error": float(std_error),
        "ci": ci,
        "ci_low": float(option_price_estimate - ci_quantile * std_error),
        "ci_high": float(option_price_estimate + ci_quantile * std_error),
        "runtime_s": float(runtime_s),
        "time_x_variance": float(runtime_s * variance_estimate),
    }
    return results


if __name__ == "__main__":
    from simulation_run.config import MODEL_PARAMS

    N = 10_000
    m = 10
    prop_counts = [N // m] * m
    bs_exact = compute_vanilla_call_BS_payoff(
        MODEL_PARAMS["S_0"], MODEL_PARAMS["K"], MODEL_PARAMS["r"], MODEL_PARAMS["sigma_2"], MODEL_PARAMS["T"]
    )

    print(f"=== Smoke test 1: European Call (n=1, C=inf) | Exact BS = {bs_exact:.4f} ===")
    european_methods = ["CMC", "Antithetic", "Stratified", "Stratified_optimal", "CV_B1"]
    seeds = np.random.SeedSequence(42).spawn(len(european_methods))
    for method, seed in zip(european_methods, seeds):
        rng = np.random.default_rng(seed)
        res = run_single_experiment(
            method, MODEL_PARAMS, n=1, N=N, barrier=np.inf, rng=rng,
            stratum_counts=prop_counts if "Stratified" in method else None,
        )
        print(
            f"{method:20s} | price={res['price']:.4f} | SE={res['std_error']:.4f} "
            f"| 95% CI=[{res['ci_low']:.4f}, {res['ci_high']:.4f}] | t={res['runtime_s']:.4f}s"
        )

    print("\n=== Smoke test 2: Barrier Up-and-Out Call (n=10, C=150) ===")
    barrier_methods = ["CMC", "Antithetic", "Stratified", "Stratified_optimal", "CV_B1", "CV_BS"]
    seeds = np.random.SeedSequence(42).spawn(len(barrier_methods))
    for method, seed in zip(barrier_methods, seeds):
        rng = np.random.default_rng(seed)
        res = run_single_experiment(
            method, MODEL_PARAMS, n=10, N=N, barrier=150.0, rng=rng,
            stratum_counts=prop_counts if "Stratified" in method else None,
        )
        print(
            f"{method:20s} | price={res['price']:.4f} | SE={res['std_error']:.4f} "
            f"| 95% CI=[{res['ci_low']:.4f}, {res['ci_high']:.4f}] | t={res['runtime_s']:.4f}s"
        )

