# train_forecast.py
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.metrics import mean_squared_error
from math import sqrt

# Statsmodels SARIMA
import statsmodels.api as sm

# Prophet
from prophet import Prophet

DATA_PATH = "data/sales.csv"   # expects columns: date, sales
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df.rename(columns={"date":"ds","sales":"y"})
    return df

def train_sarima(train_series, order=(1,1,1), seasonal_order=(0,1,1,12)):
    # train_series: pd.Series indexed by date or simple series
    model = sm.tsa.statespace.SARIMAX(train_series,
                                      order=order,
                                      seasonal_order=seasonal_order,
                                      enforce_stationarity=False,
                                      enforce_invertibility=False)
    res = model.fit(disp=False)
    return res

def train_prophet(df_train):
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.fit(df_train)
    return m

def train_and_save():
    df = load_data()
    # split train/test (last 12 as test)
    test_periods = 12
    df_train = df[:-test_periods]
    df_test = df[-test_periods:]
    print(f"Train: {len(df_train)} rows, Test: {len(df_test)} rows")

    # SARIMA needs a series (use monthly freq if monthly data)
    sarima_res = train_sarima(df_train['y'], order=(1,1,1), seasonal_order=(1,1,1,12))
    joblib.dump(sarima_res, MODEL_DIR/"sarima_model.pkl")
    print("Saved SARIMA model.")

    # Prophet
    prophet_model = train_prophet(df_train)
    joblib.dump(prophet_model, MODEL_DIR/"prophet_model.pkl")
    print("Saved Prophet model.")

    # quick evaluation on test
    # SARIMA forecast
    sarima_forecast = sarima_res.get_forecast(steps=test_periods).predicted_mean
    prophet_future = prophet_model.make_future_dataframe(periods=test_periods, freq=None)
    prophet_fore = prophet_model.predict(prophet_future)
    prophet_fore_test = prophet_fore.tail(test_periods)['yhat'].values

    rmse_sarima = sqrt(mean_squared_error(df_test['y'], sarima_forecast))
    rmse_prophet = sqrt(mean_squared_error(df_test['y'], prophet_fore_test))

    print(f"SARIMA RMSE: {rmse_sarima:.3f}")
    print(f"Prophet RMSE: {rmse_prophet:.3f}")

if _name_ == "_main_":
    train_and_save()