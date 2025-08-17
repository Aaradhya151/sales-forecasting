# evaluate_forecast.py
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from math import sqrt
from sklearn.metrics import mean_squared_error

MODEL_DIR = Path("models")
DATA_PATH = "data/sales.csv"

def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df.rename(columns={"date":"ds","sales":"y"})
    return df

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # avoid division by zero
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def evaluate():
    df = load_data()
    test_periods = 12
    df_train = df[:-test_periods]
    df_test = df[-test_periods:]

    # load models
    sarima_res = joblib.load(MODEL_DIR/"sarima_model.pkl")
    prophet_model = joblib.load(MODEL_DIR/"prophet_model.pkl")

    # SARIMA forecast
    sarima_fore = sarima_res.get_forecast(steps=test_periods).predicted_mean
    # Prophet forecast
    future = prophet_model.make_future_dataframe(periods=test_periods, freq=None)
    prophet_fore = prophet_model.predict(future).tail(test_periods)['yhat'].values

    rmse_sarima = sqrt(mean_squared_error(df_test['y'], sarima_fore))
    rmse_prophet = sqrt(mean_squared_error(df_test['y'], prophet_fore))
    mape_sarima = mape(df_test['y'], sarima_fore)
    mape_prophet = mape(df_test['y'], prophet_fore)

    results = pd.DataFrame({
        "model":["SARIMA","Prophet"],
        "RMSE":[rmse_sarima, rmse_prophet],
        "MAPE":[mape_sarima, mape_prophet]
    })
    print(results)
    results.to_csv(MODEL_DIR/"evaluation_comparison.csv", index=False)
    print("Saved evaluation_comparison.csv")

if _name_ == "_main_":
    evaluate()