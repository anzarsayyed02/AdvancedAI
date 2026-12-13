#P6 B : Time Series Forecasting and Anomaly Detection
#daily-min-temperatures.csv yeh file lagegi 

print("Practical 6b Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

from sklearn.preprocessing import MinMaxScaler

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error
)

tf.random.set_seed(42)
np.random.seed(42)

print("TensorFlow Version:", tf.__version__)

os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ==========================================
# PART A: SALES FORECASTING USING MLP
# ==========================================

print("\n===== PART A: SALES FORECASTING =====")

sales = np.array([

    10, 12, 13, 12, 14,
    15, 16, 18, 17, 19

]).reshape(-1, 1)

print("Original Sales Data:", sales.flatten())


# Normalize Sales Data

scaler = MinMaxScaler()

sales_scaled = scaler.fit_transform(
    sales
).flatten()

n_steps = 3


# Create Sliding Windows

X = np.array([

    sales_scaled[i:i + n_steps]

    for i in range(
        len(sales_scaled) - n_steps
    )

])

y = np.array([

    sales_scaled[i + n_steps]

    for i in range(
        len(sales_scaled) - n_steps
    )

])

print("\nSliding Windows (Scaled):")

print(X.round(3))

print("\nTargets:")

print(y.round(3))


# ==========================================
# BUILD MLP MODEL
# ==========================================

mlp = keras.Sequential([

    keras.Input(shape=(n_steps,)),

    layers.Dense(
        8,
        activation="relu"
    ),

    layers.Dense(1)

], name="sales_forecasting_mlp")

mlp.compile(

    optimizer=keras.optimizers.Adam(0.01),

    loss="mse"

)

mlp.summary()


# Train MLP Model

print("\nTraining MLP Model...", flush=True)

mlp.fit(

    X,

    y,

    epochs=500,

    verbose=0

)

print("MLP Training Completed!")


# Predict Sales for Day 11

x_input = scaler.transform(

    np.array([18, 17, 19]).reshape(-1, 1)

).reshape(1, n_steps)

y_pred = scaler.inverse_transform(

    mlp.predict(
        x_input,
        verbose=0
    )

)[0][0]

print("\n===== SALES FORECASTING RESULT =====")

print("Previous Sales: 18, 17, 19")

print(
    f"Predicted Sales on Day 11: {y_pred:.2f}"
)

print("\nPart A Completed Successfully!")


# ==========================================
# PART B: TEMPERATURE FORECASTING
# ==========================================

print("\n===== PART B: TEMPERATURE FORECASTING =====")

path = "daily-min-temperatures.csv"

url = (
    "https://raw.githubusercontent.com/"
    "jbrownlee/Datasets/master/"
    "daily-min-temperatures.csv"
)


# Load Dataset

if os.path.exists(path):

    print("Loading Local Dataset...")

    df = pd.read_csv(
        path,
        parse_dates=["Date"]
    )

else:

    print("Downloading Dataset...", flush=True)

    df = pd.read_csv(
        url,
        parse_dates=["Date"]
    )

    df.to_csv(
        path,
        index=False
    )

print("Dataset Loaded Successfully!")


# Display Dataset Information

print("\n===== DATASET INFORMATION =====")

print(df.head())

print("\nTotal Rows:", len(df))

print(
    "Starting Date:",
    df.Date.min().date()
)

print(
    "Ending Date:",
    df.Date.max().date()
)

print("\nTemperature Statistics:")

print(
    df["Temp"].describe().round(2)
)


# ==========================================
# PLOT ORIGINAL TEMPERATURE DATA
# ==========================================

plt.figure(figsize=(12, 3))

plt.plot(

    df.Date,

    df.Temp,

    lw=0.6

)

plt.title(
    "Daily Minimum Temperature, Melbourne"
)

plt.xlabel("Date")

plt.ylabel("Temperature (°C)")

plt.grid(True)

plt.tight_layout()

plt.show()


# ==========================================
# DATA PREPROCESSING
# ==========================================

print("\nPreprocessing Temperature Data...")

data = df["Temp"].values.astype("float32")

split = int(len(data) * 0.8)


# Calculate Statistics from Training Data Only

mean = data[:split].mean()

std = data[:split].std()

norm = (data - mean) / std

print(
    f"Training Mean: {mean:.3f}"
)

print(
    f"Training Standard Deviation: {std:.3f}"
)

print("Training Records:", split)

print("Testing Records:", len(data) - split)


# Create 14-Day Sliding Windows

seq_length = 14

def windows(series):

    X = np.array([

        series[i:i + seq_length]

        for i in range(
            len(series) - seq_length
        )

    ])

    return X[..., None], series[seq_length:]


X_train, y_train = windows(

    norm[:split]

)

X_test, y_test = windows(

    norm[split - seq_length:]

)

print("\n===== TRAINING AND TESTING DATA =====")

print("X_train:", X_train.shape)

print("y_train:", y_train.shape)

print("X_test:", X_test.shape)

print("y_test:", y_test.shape)

print("Sequence Length:", seq_length)


# ==========================================
# BUILD RNN AND LSTM MODELS
# ==========================================

def build(kind):

    if kind == "SimpleRNN":

        rnn = layers.SimpleRNN(

            32,

            activation="tanh"

        )

    else:

        rnn = layers.LSTM(32)

    model = keras.Sequential([

        keras.Input(
            shape=(seq_length, 1)
        ),

        rnn,

        layers.Dense(1)

    ], name=kind)

    model.compile(

        optimizer="adam",

        loss="mse"

    )

    return model


# ==========================================
# TRAIN SIMPLERNN AND LSTM
# ==========================================

models = {}

preds = {}

histories = {}

for kind in ["SimpleRNN", "LSTM"]:

    print(
        f"\n===== TRAINING {kind} MODEL =====",
        flush=True
    )

    m = build(kind)

    m.summary()

    history = m.fit(

        X_train,

        y_train,

        epochs=20,

        batch_size=32,

        validation_split=0.1,

        verbose=2,

        callbacks=[

            keras.callbacks.EarlyStopping(

                patience=4,

                restore_best_weights=True

            )

        ]

    )

    p = (

        m.predict(
            X_test,
            verbose=0
        ).ravel() * std + mean

    )

    models[kind] = m

    preds[kind] = p

    histories[kind] = history.history

    print(
        f"{kind} Training Completed!"
    )


# ==========================================
# EVALUATE FORECASTING MODELS
# ==========================================

true = y_test * std + mean

# Naive Baseline: Tomorrow = Today

naive = data[split - 1:-1]

print("\n===== MODEL COMPARISON =====")

print(
    f"{'Model':<22}"
    f"{'RMSE':>8}"
    f"{'MAE':>8}"
)

evaluation = {}

all_predictions = {

    "Naive (yesterday)": naive,

    "SimpleRNN": preds["SimpleRNN"],

    "LSTM": preds["LSTM"]

}

for name, p in all_predictions.items():

    rmse = np.sqrt(

        mean_squared_error(
            true,
            p
        )

    )

    mae = mean_absolute_error(
        true,
        p
    )

    evaluation[name] = (rmse, mae)

    print(

        f"{name:<22}"

        f"{rmse:8.3f}"

        f"{mae:8.3f}"

    )


# Display Sample Predictions

print("\n===== SAMPLE LSTM PREDICTIONS =====")

for t, p in zip(

    true[:5],

    preds["LSTM"][:5]

):

    print(

        f"Actual: {t:.2f} °C | "

        f"Predicted: {p:.2f} °C"

    )


# ==========================================
# PLOT ACTUAL VS PREDICTED TEMPERATURE
# ==========================================

dates = df.Date.values[split:]

plt.figure(figsize=(12, 4.5))

plt.plot(

    dates,

    true,

    label="Actual Temperature",

    lw=1

)

plt.plot(

    dates,

    preds["LSTM"],

    label="LSTM Predicted",

    lw=1

)

plt.xlabel("Date")

plt.ylabel("Temperature (°C)")

plt.title(
    "Daily Minimum Temperature: Actual vs Predicted"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

print("\nPart B Completed Successfully!")


# ==========================================
# PART C: ANOMALY DETECTION
# ==========================================

print("\n===== PART C: ANOMALY DETECTION =====")

print(
    "Calculating Forecast Errors...",
    flush=True
)


# Predict Training Data

train_pred = (

    models["LSTM"].predict(

        X_train,

        verbose=0

    ).ravel() * std + mean

)


# Calculate Training Errors

train_err = np.abs(

    y_train * std + mean - train_pred

)


# Calculate Anomaly Threshold

threshold = (

    train_err.mean()

    + 3 * train_err.std()

)


# Calculate Testing Errors

test_err = np.abs(

    true - preds["LSTM"]

)


# Identify Anomalies

anom = test_err > threshold

print("\n===== ANOMALY DETECTION RESULTS =====")

print(
    f"Mean Training Error: {train_err.mean():.2f}"
)

print(
    f"Error Threshold: {threshold:.2f} °C"
)

print(
    "Total Testing Days:",
    len(anom)
)

print(
    "Anomalies Detected:",
    anom.sum()
)


# Display Anomaly Details

anomaly_df = pd.DataFrame({

    "Date": pd.to_datetime(
        dates[anom]
    ).date,

    "Actual": true[anom].round(1),

    "Predicted": preds["LSTM"][anom].round(1),

    "Error": test_err[anom].round(1)

})

print("\nDetected Anomalies:")

if anomaly_df.empty:

    print("No Anomalies Detected.")

else:

    print(
        anomaly_df.to_string(index=False)
    )


# ==========================================
# PLOT DETECTED ANOMALIES
# ==========================================

plt.figure(figsize=(12, 4))

plt.plot(

    dates,

    true,

    lw=0.8,

    label="Temperature"

)

plt.scatter(

    dates[anom],

    true[anom],

    color="red",

    zorder=3,

    label="Anomaly"

)

plt.title(
    "Anomalous Days Detected by LSTM Forecaster"
)

plt.xlabel("Date")

plt.ylabel("Temperature (°C)")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

print("\nPart C Completed Successfully!")


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

print("\nPART A: SALES FORECASTING")

print(

    f"Predicted Sales on Day 11: "

    f"{y_pred:.2f}"

)

print("\nPART B: TEMPERATURE FORECASTING")

print("Total Records:", len(df))

print("Training Windows:", len(X_train))

print("Testing Windows:", len(X_test))

print("Lookback Window:", seq_length)

for name, (rmse, mae) in evaluation.items():

    print(

        f"{name}: "

        f"RMSE = {rmse:.3f}, "

        f"MAE = {mae:.3f}"

    )

print("\nPART C: ANOMALY DETECTION")

print(
    f"Anomaly Threshold: {threshold:.2f} °C"
)

print(
    "Total Anomalies:",
    anom.sum()
)

print(
    "Total Testing Days:",
    len(anom)
)

print("\n===================================")

print("\nPractical 6b Completed Successfully!")
