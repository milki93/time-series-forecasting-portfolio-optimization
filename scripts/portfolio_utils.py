import numpy as np
import pandas as pd

def portfolio_return(weights, expected_returns, annualization_factor=252):
    return np.sum(expected_returns * weights) * annualization_factor

def portfolio_volatility(weights, cov_matrix_annual, annualization_factor=252):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix_annual, weights))) * np.sqrt(annualization_factor)

def negative_sharpe_ratio(weights, expected_returns, cov_matrix_annual, risk_free_rate=0.01, annualization_factor=252):
    p_return = portfolio_return(weights, expected_returns, annualization_factor)
    p_volatility = portfolio_volatility(weights, cov_matrix_annual, annualization_factor)
    return -(p_return - risk_free_rate) / p_volatility

def min_volatility(weights, cov_matrix_annual, annualization_factor=252):
    return portfolio_volatility(weights, cov_matrix_annual, annualization_factor)

