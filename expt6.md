# Lab 6: Time Series Analysis

## Aim
Study of Time Series Analysis - Checking Stationary, Converting a non-stationary data to stationary, Implementing Dickey Fuller Test, Plot ACF and PACF, Generating the ARIMA plot, TSA Forecasting.

## Short Explanation
Time series analysis analyzes sequences of data points collected over time.
* **Stationarity:** The statistical properties (mean, variance) of the series are constant over time.
* **Dickey-Fuller Test:** Statistical significance test to check for the presence of a unit root (non-stationarity).
* **ACF & PACF:** Plots used to identify Autoregressive (AR) and Moving Average (MA) parameters.
* **ARIMA:** AutoRegressive Integrated Moving Average forecasting model with parameters $p, d, q$.

---

## Jupyter Notebook Cells

### Cell 1: Import Libraries and Generate Sample Series
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA

np.random.seed(42)
time = np.arange(100)
data = np.random.randn(100) + 0.1 * time # Non-stationary data with a trend

# Plot the time series
plt.plot(time, data)
plt.title('Non-Stationary Time Series')
plt.xlabel('Time')
plt.ylabel('Value')
plt.show()
```

### Cell 2: Define Stationarity Check Function
```python
# a. Checking Stationarity
def check_stationarity(ts):
    result = adfuller(ts)
    print('ADF Statistic:', result[0])
    print('p-value:', result[1])
    print('Critical Values:', result[4])
```

### Cell 3: Convert to Stationary (Differencing) and Test
```python
# b. Converting to Stationary (e.g., Differencing)
stationary_data = np.diff(data, n=1)

# c. Implementing Dickey-Fuller Test
print("\nDickey-Fuller Test for Stationarity:")
check_stationarity(stationary_data)
```

### Cell 4: Plot ACF and PACF
```python
# d. Plotting ACF and PACF
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(stationary_data, ax=ax1, lags=20)
plot_pacf(stationary_data, ax=ax2, lags=20)
plt.show()
```

### Cell 5: Fit ARIMA Model and Generate Forecast
```python
# e. Generating the ARIMA Plot
order = (1, 1, 1) # Example ARIMA order
model = ARIMA(data, order=order)
results = model.fit()

# f. Time Series Analysis Forecasting
forecast_steps = 10
forecast_values = results.get_forecast(steps=forecast_steps).predicted_mean

# Plotting original data and forecast
plt.plot(time, data, label='Original Data')
plt.plot(np.arange(100, 100 + forecast_steps), forecast_values, label='Forecast')
plt.title('Time Series Forecasting with ARIMA')
plt.xlabel('Time')
plt.ylabel('Value')
plt.legend()
plt.show()
```
