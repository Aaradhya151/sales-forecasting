# app_streamlit.py
import streamlit as st
import pandas as pd
from pathlib import Path
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="Sales Forecasting")

DATA_PATH = "data/sales.csv"
MODEL_DIR = Path("models")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df

st.title("Sales Forecasting — Compare Models")
df = load_data()
st.subheader("Historical Data")
st.line_chart(data=df.rename(columns={"date":"ds","sales":"y"}).set_index("ds")["y"])

st.sidebar.header("Forecast Controls")
horizon = st.sidebar.number_input("Forecast horizon (periods)", min_value=1, max_value=36, value=12)
model_choice = st.sidebar.selectbox("Choose model", ["SARIMA","Prophet"])

# Load model
if model_choice == "SARIMA":
    model = joblib.load(MODEL_DIR/"sarima_model.pkl")
    forecast = model.get_forecast(steps=horizon).predicted_mean
    # create forecast df with dates
    last_date = pd.to_datetime(df['date']).iloc[-1]
    freq = pd.infer_freq(pd.to_datetime(df['date'])) or 'M'
    future_dates = pd.date_range(start=last_date, periods=horizon+1, freq=freq)[1:]
    fore_df = pd.DataFrame({"ds":future_dates, "yhat":forecast})
else:
    prophet_model = joblib.load(MODEL_DIR/"prophet_model.pkl")
    future = prophet_model.make_future_dataframe(periods=horizon, freq=None)
    forecast_full = prophet_model.predict(future)
    fore_df = forecast_full.tail(horizon)[['ds','yhat']]

st.subheader(f"Forecast using {model_choice}")
fig = go.Figure()
fig.add_trace(go.Scatter(x=pd.to_datetime(df['date']), y=df['sales'], name="Actual"))
fig.add_trace(go.Scatter(x=fore_df['ds'], y=fore_df['yhat'], name="Forecast"))
fig.update_layout(height=500)
st.plotly_chart(fig, use_container_width=True)

st.download_button("Download forecast CSV", data=fore_df.to_csv(index=False), file_name=f"forecast_{model_choice}.csv")