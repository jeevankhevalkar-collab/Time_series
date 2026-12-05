import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from main import (
    load_airline_data,
    prepare_series,
    evaluate_model,
    forecast_future,
)

st.set_page_config(page_title="Time Series Analysis", page_icon="📈", layout="wide")
st.title("📈 Time Series Analysis - ARIMA & SARIMA")
st.write("Airline Passengers dataset पर time-series analysis, model comparison और forecasting.")

# Sidebar: data source
st.sidebar.header("Dataset Settings")
data_source = st.sidebar.radio("Choose Dataset", ["Default Airline Dataset", "Upload CSV"])

try:
    if data_source == "Default Airline Dataset":
        df = load_airline_data()
        date_col = "Month"
        value_col = "Passengers"
        st.sidebar.success("Default dataset loaded")
        st.sidebar.download_button(
            "⬇️ Download Airline CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="airline-passengers.csv",
            mime="text/csv",
        )
    else:
        uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
        if uploaded_file is None:
            st.info("अपनी CSV upload करें या sidebar में Default Airline Dataset चुनें।")
            st.stop()
        df = pd.read_csv(uploaded_file)
        if len(df.columns) < 2:
            st.error("CSV में कम से कम Date और Value के दो columns होने चाहिए।")
            st.stop()
        date_col = st.sidebar.selectbox("Date column", df.columns)
        value_options = [col for col in df.columns if col != date_col]
        value_col = st.sidebar.selectbox("Target / Value column", value_options)

    series = prepare_series(df, date_col, value_col)
except Exception as exc:
    st.error(f"Dataset error: {exc}")
    st.stop()

st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

col1, col2, col3 = st.columns(3)
col1.metric("Total Observations", f"{len(series):,}")
col2.metric("Start Date", str(series.index.min().date()))
col3.metric("End Date", str(series.index.max().date()))

st.subheader("Time Series Plot")
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(series.index, series.values, label=value_col)
ax.set_xlabel("Date")
ax.set_ylabel(value_col)
ax.legend()
ax.grid(alpha=0.25)
st.pyplot(fig)
plt.close(fig)

# Model parameters
st.sidebar.header("Model Parameters")
test_size = st.sidebar.slider(
    "Test observations",
    min_value=1,
    max_value=max(1, min(36, len(series) - 10)),
    value=min(12, max(1, len(series) - 10)),
)

st.sidebar.subheader("ARIMA (p, d, q)")
arima_p = st.sidebar.number_input("ARIMA p", min_value=0, max_value=5, value=2, step=1)
arima_d = st.sidebar.number_input("ARIMA d", min_value=0, max_value=2, value=1, step=1)
arima_q = st.sidebar.number_input("ARIMA q", min_value=0, max_value=5, value=2, step=1)

st.sidebar.subheader("SARIMA")
sarima_p = st.sidebar.number_input("SARIMA p", min_value=0, max_value=5, value=1, step=1)
sarima_d = st.sidebar.number_input("SARIMA d", min_value=0, max_value=2, value=1, step=1)
sarima_q = st.sidebar.number_input("SARIMA q", min_value=0, max_value=5, value=1, step=1)
seasonal_P = st.sidebar.number_input("Seasonal P", min_value=0, max_value=3, value=1, step=1)
seasonal_D = st.sidebar.number_input("Seasonal D", min_value=0, max_value=2, value=1, step=1)
seasonal_Q = st.sidebar.number_input("Seasonal Q", min_value=0, max_value=3, value=1, step=1)
seasonal_period = st.sidebar.number_input("Seasonal period (s)", min_value=2, max_value=24, value=12, step=1)

arima_order = (int(arima_p), int(arima_d), int(arima_q))
sarima_order = (int(sarima_p), int(sarima_d), int(sarima_q))
seasonal_order = (int(seasonal_P), int(seasonal_D), int(seasonal_Q), int(seasonal_period))

st.subheader("ARIMA and SARIMA Model Comparison")
if st.button("Run Both Models", type="primary"):
    results = []
    comparison_data = {}

    with st.spinner("ARIMA model training and evaluation..."):
        try:
            pred, mae, rmse = evaluate_model(
                series, int(test_size), "ARIMA", arima_order
            )
            results.append({"Model": "ARIMA", "MAE": mae, "RMSE": rmse})
            comparison_data["ARIMA"] = pred
        except Exception as exc:
            st.error(f"ARIMA error: {exc}")

    with st.spinner("SARIMA model training and evaluation..."):
        try:
            pred, mae, rmse = evaluate_model(
                series, int(test_size), "SARIMA", sarima_order, seasonal_order
            )
            results.append({"Model": "SARIMA", "MAE": mae, "RMSE": rmse})
            comparison_data["SARIMA"] = pred
        except Exception as exc:
            st.error(f"SARIMA error: {exc}")

    if results:
        st.session_state["model_results"] = pd.DataFrame(results)
        st.session_state["comparison_data"] = comparison_data
        st.success("Model evaluation completed!")

if "model_results" in st.session_state:
    st.dataframe(st.session_state["model_results"], use_container_width=True)

    for model_name, pred_df in st.session_state["comparison_data"].items():
        st.markdown(f"#### {model_name}: Actual vs Predicted")
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(pred_df.index, pred_df["Actual"], label="Actual")
        ax.plot(pred_df.index, pred_df["Predicted"], label="Predicted")
        ax.set_xlabel("Date")
        ax.set_ylabel(value_col)
        ax.legend()
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

# Future forecast
st.subheader("Future Forecast")
forecast_model = st.selectbox("Select model for future forecasting", ["ARIMA", "SARIMA"])
forecast_steps = st.slider("Forecast future periods", min_value=1, max_value=36, value=12)

if st.button("Generate Future Forecast"):
    try:
        if forecast_model == "ARIMA":
            forecast_df = forecast_future(
                series, forecast_steps, "ARIMA", arima_order
            )
        else:
            forecast_df = forecast_future(
                series, forecast_steps, "SARIMA", sarima_order, seasonal_order
            )

        st.dataframe(forecast_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(series.index, series.values, label="Historical")
        ax.plot(forecast_df.index, forecast_df["Forecast"], label="Forecast")
        ax.fill_between(
            forecast_df.index,
            forecast_df["Lower CI"],
            forecast_df["Upper CI"],
            alpha=0.2,
            label="Confidence interval",
        )
        ax.set_xlabel("Date")
        ax.set_ylabel(value_col)
        ax.legend()
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

        st.download_button(
            "⬇️ Download Forecast CSV",
            data=forecast_df.to_csv(index_label="Date").encode("utf-8"),
            file_name=f"{forecast_model.lower()}_forecast.csv",
            mime="text/csv",
        )
        st.success(f"{forecast_model} forecasting completed!")
    except Exception as exc:
        st.error(f"Forecast error: {exc}")
