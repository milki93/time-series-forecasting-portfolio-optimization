import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout


def forecast_future_single_run(model, last_days_scaled, num_prediction_days, scaler, look_back):
    forecast_input = list(last_days_scaled)
    future_predictions_scaled = []

    for _ in range(num_prediction_days):
        X_input = np.array(forecast_input[-look_back:]).reshape(1, look_back, 1)
        predicted_scaled_price = model.predict(X_input, verbose=0)[0, 0]
        future_predictions_scaled.append(predicted_scaled_price)
        forecast_input.append(predicted_scaled_price) # Append the prediction to the input for the next step

    future_predictions = scaler.inverse_transform(np.array(future_predictions_scaled).reshape(-1, 1))
    return future_predictions.flatten()

def forecast_future_with_confidence(model, last_days_scaled, num_prediction_days, scaler, look_back, n_simulations=100):
    forecast_input_base = list(last_days_scaled)
    all_simulations = []

    for _ in range(n_simulations):
        forecast_input = list(forecast_input_base)
        single_simulation = []
        for _ in range(num_prediction_days):
            X_input = np.array(forecast_input[-look_back:]).reshape(1, look_back, 1)
            predicted_scaled_price = model.predict(X_input, verbose=0)[0, 0]
            
            # Add some noise to the prediction to simulate uncertainty for confidence intervals
            # The noise level can be adjusted. Here, it's a simple normal distribution around the prediction.
            noise = np.random.normal(0, 0.01) # Adjust std dev based on expected volatility
            predicted_scaled_price_with_noise = predicted_scaled_price + noise
            
            single_simulation.append(predicted_scaled_price_with_noise)
            forecast_input.append(predicted_scaled_price_with_noise) # Append the noisy prediction for the next step
        all_simulations.append(scaler.inverse_transform(np.array(single_simulation).reshape(-1, 1)).flatten())

    all_simulations = np.array(all_simulations)
    mean_forecast = np.mean(all_simulations, axis=0)
    # Calculate 95% confidence intervals (2.5th and 97.5th percentiles)
    lower_bound = np.percentile(all_simulations, 2.5, axis=0)
    upper_bound = np.percentile(all_simulations, 97.5, axis=0)
    
    return mean_forecast, lower_bound, upper_bound

