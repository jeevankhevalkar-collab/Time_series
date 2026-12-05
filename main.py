
import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.metrics import mean_absolute_error, mean_squared_error


# ----------------------------------
# Load Airline Dataset
# ----------------------------------

def load_airline_data():

    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"

    df = pd.read_csv(url)

    df.columns = df.columns.str.strip()

    df["Month"] = pd.to_datetime(
        df["Month"], errors="coerce"
    )

    df["Passengers"] = pd.to_numeric(
        df["Passengers"], errors="coerce"
    )

    df = df.dropna(subset=["Month", "Passengers"])

    if len(df) < 20:
        raise ValueError(
            f"Airline dataset में केवल {len(df)} rows मिलीं। "
            "Dataset दोबारा load करें।"
        )

    return df


# ----------------------------------
# Prepare Time Series
# ----------------------------------

def prepare_series(df, date_col, value_col):

    df = df.copy()

    df.columns = df.columns.str.strip()

    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' नहीं मिला।")

    if value_col not in df.columns:
        raise ValueError(f"Value column '{value_col}' नहीं मिला।")

    df[date_col] = pd.to_datetime(
        df[date_col], errors="coerce"
    )

    df[value_col] = pd.to_numeric(
        df[value_col], errors="coerce"
    )

    df = df.dropna(subset=[date_col, value_col])

    df = df.sort_values(date_col)

    df = df.drop_duplicates(
        subset=[date_col], keep="last"
    )

    if len(df) < 20:
        raise ValueError(
            f"केवल {len(df)} valid observations मिले। "
            "कम से कम 20 observations जरूरी हैं।"
        )

    series = df.set_index(date_col)[value_col]

    series.index.name = "Date"
    series.name = value_col

    return series


# ----------------------------------
# ARIMA Model
# ----------------------------------

def fit_arima(train, order=(2, 1, 2)):

    model = ARIMA(
        train,
        order=order
    )

    return model.fit()


# ----------------------------------
# SARIMA Model
# ----------------------------------

def fit_sarima(
    train,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 12)
):

    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    return model.fit(disp=False)


# ----------------------------------
# Model Evaluation
# ----------------------------------

def evaluate_model(
    series,
    test_size,
    model_name,
    order,
    seasonal_order=None
):

    if test_size <= 0 or test_size >= len(series):
        raise ValueError("Invalid test size.")

    train = series.iloc[:-test_size]
    test = series.iloc[-test_size:]

    if model_name == "ARIMA":

        fitted = fit_arima(train, order)

    elif model_name == "SARIMA":

        fitted = fit_sarima(
            train,
            order,
            seasonal_order
        )

    else:
        raise ValueError("Invalid model name.")

    predictions = fitted.forecast(
        steps=len(test)
    )

    predictions = pd.Series(
        np.asarray(predictions),
        index=test.index
    )

    mae = mean_absolute_error(
        test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(test, predictions)
    )

    comparison = pd.DataFrame({
        "Actual": test,
        "Predicted": predictions
    })

    return comparison, float(mae), float(rmse)


# ----------------------------------
# Future Forecast
# ----------------------------------

def forecast_future(
    series,
    steps,
    model_name,
    order,
    seasonal_order=None
):

    if model_name == "ARIMA":

        fitted = fit_arima(
            series, order
        )

    elif model_name == "SARIMA":

        fitted = fit_sarima(
            series,
            order,
            seasonal_order
        )

    else:
        raise ValueError("Invalid model name.")

    forecast_result = fitted.get_forecast(
        steps=steps
    )

    mean = forecast_result.predicted_mean
    confidence = forecast_result.conf_int()

    return pd.DataFrame({
        "Forecast": np.asarray(mean),
        "Lower CI": np.asarray(confidence.iloc[:, 0]),
        "Upper CI": np.asarray(confidence.iloc[:, 1])
    }, index=mean.index)
