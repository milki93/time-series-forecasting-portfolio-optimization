import pandas as pd
from statsmodels.tsa.stattools import adfuller

def adf_test(series, title=''):
    print(f'Augmented Dickey-Fuler Test: {title}')
    result = adfuller(series.dropna(), autolag='AIC')
    labels = ['ADF Statistic', 'p-value', '#Lags Used', 'Number of Observations Used']
    for value, label in zip(result, labels):
        print(f'{label}: {value:.4f}')
    if result[1] <= 0.05:
        print("Strong evidence against the null hypothesis, series is stationary")
    else:
        print("Weak evidence against the null hypothesis, series is non-stationary")
