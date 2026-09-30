import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import mlflow


MODEL_PATH = "models/saved/lstm_model.pt"
SCALER_PATH = "models/saved/lstm_scaler.npy"

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT = "AutoMartAI-LSTM"

SEQ_LENGTH = 7
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2


class LSTMModel(nn.Module):
    def __init__(
        self,
        input_size=1,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"Scaler file not found: {SCALER_PATH}"
        )

    scaler = joblib.load(SCALER_PATH)

    model = LSTMModel(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model, scaler


def prepare_daily_sales(df):

    data = df.copy()

    if "Date" not in data.columns:
        raise ValueError(
            "Dataset must contain a 'Date' column."
        )

    if "Quantity_Sold" not in data.columns:
        raise ValueError(
            "Dataset must contain a 'Quantity_Sold' column."
        )

    data["Date"] = pd.to_datetime(data["Date"])

    daily_sales = (
        data.groupby("Date")["Quantity_Sold"]
        .sum()
        .sort_index()
    )

    return daily_sales


def create_sequence(df, seq_length=SEQ_LENGTH):

    daily_sales = prepare_daily_sales(df)

    if len(daily_sales) < seq_length:
        raise ValueError(
            f"Need at least {seq_length} days of sales data. "
            f"Only {len(daily_sales)} days available."
        )

    last_values = daily_sales.iloc[-seq_length:].values.astype(float)

    return last_values


def predict_future(
    model,
    scaler,
    df,
    seq_length=SEQ_LENGTH
):

    last_values = create_sequence(
        df,
        seq_length
    )

    scaled_values = scaler.transform(
        last_values.reshape(-1, 1)
    )

    tensor = torch.tensor(
        scaled_values,
        dtype=torch.float32
    ).unsqueeze(0)

    model.eval()

    with torch.no_grad():

        prediction_scaled = model(
            tensor
        ).item()

    prediction_original = scaler.inverse_transform(
        np.array(
            [[prediction_scaled]]
        )
    )[0, 0]

    return float(prediction_original)


def prediction_with_range(
    model,
    scaler,
    df,
    seq_length=SEQ_LENGTH,
    margin=0.10
):

    prediction = predict_future(
        model,
        scaler,
        df,
        seq_length
    )

    lower = prediction * (1 - margin)
    upper = prediction * (1 + margin)

    return (
        float(prediction),
        float(lower),
        float(upper)
    )


def start_mlflow_run():

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT
    )

    return mlflow.start_run(
        run_name="Univariate-LSTM-Inference"
    )


def log_inference_run(
    prediction,
    lower=None,
    upper=None
):

    with start_mlflow_run():

        mlflow.log_param(
            "model_type",
            "univariate_lstm"
        )

        mlflow.log_param(
            "input_features",
            1
        )

        mlflow.log_param(
            "sequence_length",
            SEQ_LENGTH
        )

        mlflow.log_param(
            "hidden_size",
            HIDDEN_SIZE
        )

        mlflow.log_param(
            "num_layers",
            NUM_LAYERS
        )

        mlflow.log_param(
            "dropout",
            DROPOUT
        )

        mlflow.log_param(
            "registered_model",
            "AutoMartAI-LSTM"
        )

        mlflow.log_param(
            "registered_model_version",
            "1"
        )

        mlflow.log_param(
            "inference_source",
            "lstm_model.pt"
        )

        mlflow.log_metric(
            "next_day_prediction",
            prediction
        )

        if lower is not None:

            mlflow.log_metric(
                "prediction_lower",
                lower
            )

        if upper is not None:

            mlflow.log_metric(
                "prediction_upper",
                upper
            )

        print(
            "[MLflow] Inference run logged successfully."
        )


def run_lstm(
    df,
    force_retrain=False
):

    print(
        "[INFO] Loading registered univariate LSTM model..."
    )

    model, scaler = load_model()

    prediction = predict_future(
        model,
        scaler,
        df
    )

    log_inference_run(
        prediction
    )

    print(
        f"[INFO] Next-day prediction: "
        f"{prediction:.2f} units"
    )

    return prediction


def run_lstm_with_range(
    df,
    force_retrain=False
):

    print(
        "[INFO] Loading registered univariate LSTM model..."
    )

    model, scaler = load_model()

    prediction, lower, upper = prediction_with_range(
        model,
        scaler,
        df
    )

    log_inference_run(
        prediction,
        lower,
        upper
    )

    print(
        f"[INFO] Next-day prediction: "
        f"{prediction:.2f} units"
    )

    print(
        f"[INFO] Prediction range: "
        f"{lower:.2f} - {upper:.2f} units"
    )

    return (
        prediction,
        lower,
        upper
    )


if __name__ == "__main__":

    import sys

    sys.path.append(
        os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                ".."
            )
        )
    )

    from utils.preprocessing import preprocess_data

    print(
        "\n=========================================="
    )

    print(
        " AutoMart-AI - Univariate LSTM"
    )

    print(
        "=========================================="
    )

    df = preprocess_data()

    model, scaler = load_model()

    prediction, lower, upper = prediction_with_range(
        model,
        scaler,
        df
    )

    log_inference_run(
        prediction,
        lower,
        upper
    )

    print(
        f"\nNext-Day Sales Prediction : "
        f"{prediction:.1f} units"
    )

    print(
        f"Prediction Range (+/-10%) : "
        f"{lower:.1f} - {upper:.1f} units"
    )

    print(
        "\nModel: Univariate LSTM"
    )

    print(
        "Registered Version: AutoMartAI-LSTM v1"
    )