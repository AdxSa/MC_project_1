import numpy as np
from scipy.stats import norm

def compute_vanilla_call_BS_payoff(S_0, K, r, sigma_2, T):
    """
    Compute the Black-Scholes price of a European call option.

    Parameters:
    S_0 (float): Initial stock price.
    K (float): Strike price.
    r (float): Risk-free interest rate.
    sigma_2 (float): Volatility squared.
    T (float): Time to maturity.

    Returns:
    float: Black-Scholes price of the call option.
    """
    sigma = np.sqrt(sigma_2)
    d1 = (np.log(S_0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    call_price = S_0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    
    return call_price

def compute_binary_call_BS_price(S_0, K, r, sigma_2, T):
    """
    Compute the Black-Scholes price of a European binary call option.

    Parameters:
    S_0 (float): Initial stock price.
    K (float): Strike price.
    r (float): Risk-free interest rate.
    sigma_2 (float): Volatility squared.
    T (float): Time to maturity.

    Returns:
    float: Black-Scholes price of the binary call option.
    """
    sigma = np.sqrt(sigma_2)
    d1 = (np.log(S_0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    binary_call_price = np.exp(-r * T) * norm.cdf(d2)

    return binary_call_price
    

def compute_discounted_payoff_vector_from_paths(stock_price_paths, K, r, T, barrier=None):
    """
    Calculate the discounted payoffs using monte carlo paths.

    Parameters:
    stock_price_paths (np.ndarray): A 2D array of stock price paths.
    K (float): Strike price.
    r (float): Risk-free interest rate.
    T (float): Time to maturity.
    barrier (float): Barrier level.

    Returns:
    np.ndarray: A vector of discounted payoffs.
    """ 
    # Calculate the payoff for a European call option
    payoffs = np.maximum(stock_price_paths[-1] - K, 0)

    # Apply barrier condition if specified (before control variate adjustment)
    if barrier is not None and np.isfinite(barrier):
        # Check i = 1, ..., n
        payoffs[stock_price_paths[1:].max(axis=0) >= barrier] = 0
    discounted_payoffs = np.exp(-r * T) * payoffs
    
    return discounted_payoffs

if __name__ == "__main__":
    # Example usage
    S_0 = 100  # Initial stock price
    K = 100    # Strike price
    r = 0.05   # Risk-free interest rate
    sigma_2 = 0.125  # Volatility squared
    T = 1      # Time to maturity

    call_price = compute_vanilla_call_BS_payoff(S_0, K, r, sigma_2, T)
    print(f"Black-Scholes Call Price: {call_price}")