import numpy as np
import scipy.stats

def generate_brownian_paths(T, n, N, rng, antithetic=False):
    """
    Generate Brownian motion paths.

    Parameters:
    T (float): Total time for the simulation.
    n (int): Number of time steps.
    N (int): Number of Brownian motion paths to generate.
    rng (np.random.Generator): Random number generator.
    antithetic (bool): Whether to use antithetic variates.


    Returns:
    np.ndarray: A 2D array where each column represents a Brownian motion path.
    """
    # Generate random increments
    if antithetic:
        # Generate N antithetic variates 
        increments = rng.normal(loc=0.0, scale=np.sqrt(T / n), size=(n, N//2))
        increments = np.column_stack((increments, -increments)).ravel().reshape(n, -1)
        if N % 2 != 0:
            # If N is odd, generate one additional path
            extra_increment = rng.normal(loc=0.0, scale=np.sqrt(T / n), size=(n, 1))
            increments = np.column_stack((increments, extra_increment))
    else:
        increments = rng.normal(loc=0.0, scale=np.sqrt(T / n), size=(n, N))

    # Cumulative sum to get the Brownian motion paths, starting from B(0) = 0
    brownian_paths = np.vstack((np.zeros((1, increments.shape[1])), np.cumsum(increments, axis=0)))

    return brownian_paths

def get_stock_price_paths(S_0, r, sigma_2, T, brownian_paths):
    """
    Generate stock price paths using the geometric Brownian motion model.

    Parameters:
    S_0 (float): Initial stock price.
    r (float): Risk-free interest rate.
    sigma_2 (float): Volatility squared.
    T (float): Total time for the simulation (to maturity).
    brownian_paths (np.ndarray): A 2D array of Brownian motion paths.

    Returns:
    np.ndarray: A 2D array where each column represents a stock price path.
    """
    num_steps = brownian_paths.shape[0] - 1  # Number of time steps
    # Calculate stock price paths using the geometric Brownian motion formula
    stock_price_paths = S_0 * np.exp((r - 0.5 * sigma_2) * np.linspace(0, T, num_steps + 1).reshape(-1, 1) + np.sqrt(sigma_2) * brownian_paths)

    return stock_price_paths

def generate_stratified_brownian_paths(T, n, stratum_counts, rng):
    """
    Generate stratified Brownian motion paths.

    Parameters:
    T (float): Total time for the simulation.
    n (int): Number of time steps.
    stratum_counts (list): List of integers specifying the number of paths in each stratum.
    rng (np.random.Generator): Random number generator.

    Returns:
    np.ndarray: A 2D array where each column represents a stratified Brownian motion path.
    """
    total_paths = sum(stratum_counts)

    # Step 1: Generate matrix A from Cholesky decomposition of covariance matrix of Brownian motion
    # A = 1/np.sqrt(n) * np.tril(np.ones((n, n)))
    # Step 2: Generate standard normal random variables Z
    Z = rng.normal(loc=0.0, scale=np.sqrt(T / n), size=(n, total_paths))
    # Step 3: Normalize Z
    Z_norm = Z / np.linalg.norm(Z, axis=0)
    # Step 4: Generate uniform random variables U
    U = rng.uniform(low=0.0, high=1.0, size=(total_paths,))
    # Step 5: Generate D2 matrix using the inverse transform sampling method
    strata = np.repeat(np.arange(len(stratum_counts)), stratum_counts)
    D2 = scipy.stats.chi2.ppf((strata + U) / len(stratum_counts), df=n)
    # Step 6: Generate Brownian paths on rings
    Z_on_rings = np.sqrt(D2) * Z_norm
    # brownian_paths = np.vstack((np.zeros((1, total_paths)), A @ Z_on_rings))
    brownian_paths = np.vstack((np.zeros((1, total_paths)), np.sqrt(T / n) * np.cumsum(Z_on_rings, axis=0)))
    return brownian_paths

if __name__ == "__main__":
    # Example usage
    T = 1.0  # Total time
    n = 100  # Number of time steps
    N = 1000  # Number of paths
    rng = np.random.default_rng(seed=42)  # Random number generator

    brownian_paths = generate_brownian_paths(T, n, N, rng)
    print("Generated Brownian paths shape:", brownian_paths.shape)

    S_0 = 100  # Initial stock price
    r = 0.05   # Risk-free interest rate
    sigma_2 = 0.2 ** 2  # Volatility squared

    stock_price_paths = get_stock_price_paths(S_0, r, sigma_2, T, brownian_paths)
    print("Generated stock price paths shape:", stock_price_paths.shape)

    stratum_counts = [100, 200, 300]  # Example stratum counts
    stratified_brownian_paths = generate_stratified_brownian_paths(T, n, stratum_counts, rng)
    print("Generated stratified Brownian paths shape:", stratified_brownian_paths.shape)
