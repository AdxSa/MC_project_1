import numpy as np

def estimate_CMC(discounted_payoffs):
    """
    Estimate the option price and variance using the standard Monte Carlo method.

    Parameters:
    discounted_payoffs (np.ndarray): A 1D array of discounted payoffs.

    Returns:
    tuple: Estimated option price and estimator variance.
    """
    
    # Estimate the option price as the average of discounted payoffs
    option_price_estimate = np.mean(discounted_payoffs)
    
    # Estimate the variance of the estimator
    variance_estimate = np.var(discounted_payoffs, ddof=1)  / len(discounted_payoffs)  # Sample variance divided by number of samples
    
    return option_price_estimate, variance_estimate


def estimate_control_variate(discounted_payoffs, control_variate_values, expected_control_variate,c=None):
    """
    Estimate the option price and estimator variance using the control variate method.

    Parameters:
    discounted_payoffs (np.ndarray): A 1D array of discounted payoffs.
    control_variate_values (np.ndarray): A 1D array of control variate values.
    expected_control_variate (float): The expected value of the control variate.
    c (float, optional): The coefficient for the control variate adjustment. If None, it will be estimated from the sample.

    Returns:
    tuple: Estimated option price and estimator variance using control variates.
    """
    
    if c is None:
        # Estimate the optimal coefficient c
        cov_matrix = np.cov(discounted_payoffs, control_variate_values)
        c = -cov_matrix[0, 1] / cov_matrix[1, 1] if cov_matrix[1, 1] > 0 else 0.0
    
    # Adjust the payoffs using the control variate
    adjusted_payoffs = discounted_payoffs + c * (control_variate_values - expected_control_variate)
    
    # Estimate the option price as the average of adjusted payoffs
    option_price_estimate = np.mean(adjusted_payoffs)
    
    # Estimate the variance of the estimator
    variance_estimate = np.var(adjusted_payoffs, ddof=1) / len(adjusted_payoffs) # variance of the estimator

    return option_price_estimate, variance_estimate

def estimate_antithetic(discounted_payoffs):
    """
    Estimate the option price and estimator variance using the antithetic variates method.

    Parameters:
    discounted_payoffs (np.ndarray): A 1D array of discounted payoffs.

    Returns:
    tuple: Estimated option price and estimator variance using antithetic variates.
    """
    
    # Split the payoffs into two halves for antithetic variates
    half_size = len(discounted_payoffs) // 2
    payoffs_1 = discounted_payoffs[:half_size]
    payoffs_2 = discounted_payoffs[half_size:2*half_size]
    
    # Average the paired payoffs
    antithetic_payoffs = (payoffs_1 + payoffs_2) / 2
    
    # Estimate the option price as the average of antithetic payoffs
    option_price_estimate = np.mean(antithetic_payoffs)
    
    # Estimate the variance of the estimator
    variance_estimate = np.var(antithetic_payoffs, ddof=1) / len(antithetic_payoffs)  
    
    return option_price_estimate, variance_estimate


def estimate_stratified(discounted_payoffs, stratum_counts):
    """
    Estimate the option price and estimator variance using the stratified sampling method.

    Parameters:
    discounted_payoffs (np.ndarray): A 1D array of discounted payoffs.
    stratum_counts (list): A list containing the number of samples in each stratum.

    Returns:
    tuple: Estimated option price and estimator variance using stratified sampling.
    """
    
    # Calculate the total number of samples
    total_samples = sum(stratum_counts)
    
    # Initialize variables for weighted average and variance
    weighted_sum = 0.0
    weighted_variance_sum = 0.0
    
    start_index = 0
    for count in stratum_counts:
        end_index = start_index + count
        stratum_payoffs = discounted_payoffs[start_index:end_index]
        
        # Calculate the mean and variance for the current stratum
        stratum_mean = np.mean(stratum_payoffs)
        stratum_variance = np.var(stratum_payoffs, ddof=1)
        
        # Weight by the proportion of samples in this stratum
        weight = 1 / len(stratum_counts)  # Equal weighting for each stratum
        
        weighted_sum += weight * stratum_mean
        weighted_variance_sum += weight**2 * stratum_variance / count
        
        start_index = end_index
    
    option_price_estimate = weighted_sum
    variance_estimate = weighted_variance_sum
    
    return option_price_estimate, variance_estimate

def generate_optimal_stratum_allocation(pilot_payoffs, pilot_stratum_counts, total_N, minimum_allocation=2):
    """
    Generate the optimal allocation of samples across strata based on pilot study results, ensuring that each stratum receives at least a minimum number of samples.
    
    Parameters:
    pilot_payoffs (np.ndarray): A 1D array of discounted payoffs from the pilot study.
    pilot_stratum_counts (list): A list containing the number of samples in each stratum from the pilot study.
    total_N (int): The total number of samples to allocate across strata.
    minimum_allocation (int): The minimum number of samples to allocate to each stratum.

    Returns:
    list: Optimal allocation of samples for each stratum, ensuring minimum allocation.
    """

    start_index = 0
    stratum_weights = []
    total_pilot_paths = sum(pilot_stratum_counts)
    total_N_to_allocate = total_N - minimum_allocation * len(pilot_stratum_counts)  # Adjust total N to account for minimum allocation

    for count in pilot_stratum_counts:
        end_index = start_index + count
        stratum_payoffs = pilot_payoffs[start_index:end_index]

        stratum_variance = np.var(stratum_payoffs, ddof=1)
        stratum_std = np.sqrt(stratum_variance)
        
        stratum_weight = stratum_std
        stratum_weights.append(stratum_weight)

        start_index = end_index

    # Calculate optimal allocation based on weights and adjusted total samples
    total_weight = sum(stratum_weights)
    if total_weight > 0:
        optimal_allocation = np.array([(total_N_to_allocate * (weight / sum(stratum_weights))) for weight in stratum_weights]) + minimum_allocation
    else: 
        # if total weight is zero, as a fallback, allocate it equally among strata
        optimal_allocation = np.array([total_N / len(pilot_stratum_counts)] * len(pilot_stratum_counts))

    # Round the allocations to the nearest integer and ensure they sum to total_N
    optimal_allocation_int = np.floor(optimal_allocation).astype(int)

    to_allocate = total_N - np.sum(optimal_allocation_int)
    if to_allocate > 0:
        # Distribute by the largest fractional parts to ensure the sum equals total_N
        order = np.argsort(optimal_allocation_int - optimal_allocation)
        optimal_allocation_int[order[:to_allocate]] += 1

    return optimal_allocation_int.tolist()

if __name__ == "__main__":
    # Example usage
    discounted_payoffs = np.array([10, 12, 11, 13, 14])
    control_variate_values = np.array([1, 2, 1.5, 2.5, 3])
    expected_control_variate = 2.0
    stratum_counts = [2, 3]

    cmc_price, cmc_variance = estimate_CMC(discounted_payoffs)
    print(f"CMC Estimate: Price = {cmc_price}, Variance = {cmc_variance}")

    cv_price, cv_variance = estimate_control_variate(discounted_payoffs, control_variate_values, expected_control_variate)
    print(f"Control Variate Estimate: Price = {cv_price}, Variance = {cv_variance}")

    antithetic_price, antithetic_variance = estimate_antithetic(discounted_payoffs)
    print(f"Antithetic Estimate: Price = {antithetic_price}, Variance = {antithetic_variance}")

    stratified_price, stratified_variance = estimate_stratified(discounted_payoffs, stratum_counts)
    print(f"Stratified Estimate: Price = {stratified_price}, Variance = {stratified_variance}")

