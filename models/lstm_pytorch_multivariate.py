import os
import sys
import contextlib
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
from sklearn.preprocessing import MinMaxScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("AutoMartAI-LSTM")
print("MLflow experiment configured")

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_PATH  = "models/saved/lstm_multivariate_model.pt"   # saved multivariate model weights
SCALER_PATH = "models/saved/lstm_multivariate_scaler.joblib" # saved multivariate scaler
SEQ_LENGTH  = 7    # days of history used per prediction
HIDDEN_SIZE = 64   # LSTM hidden units
EPOCHS      = 20   # max training epochs
LR          = 0.001
PATIENCE    = 5    # early-stopping: stop if no improvement for N epochs

FEATURE_COLUMNS = [
    "Quantity_Sold",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "Festival",
    "Selling_Price",
    "Cost_Price",
]

# ── Reproducibility ───────────────────────────────────────────────────────────
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ── Feature Construction Helper ───────────────────────────────────────────────
def construct_daily_features(df):
    """
    Aggregates transaction data to daily series and constructs multivariate features.
    No future data is used in feature construction.

    Festival aggregation rationale:
      In transaction data, Festival is binary (0 or 1) per transaction row.
      Across dates, individual transactions on a given date may be tagged 1 while others are 0.
      Using mean() computes the daily proportion of festival transactions (0.0 to 1.0),
      providing a smooth, realistic intensity measure of festival activity without artificially
      converting 66% of days into binary 1.0 festival events.
    """
    daily = df.groupby("Date").agg({
        "Quantity_Sold": "sum",
        "Selling_Price": "mean",
        "Cost_Price": "mean",
        "Festival": "mean"
    }).sort_index()

    day_of_week = daily.index.dayofweek
    month = daily.index.month

    daily["day_of_week_sin"] = np.sin(2 * np.pi * day_of_week / 7.0)
    daily["day_of_week_cos"] = np.cos(2 * np.pi * day_of_week / 7.0)
    daily["month_sin"]       = np.sin(2 * np.pi * (month - 1) / 12.0)
    daily["month_cos"]       = np.cos(2 * np.pi * (month - 1) / 12.0)

    return daily[FEATURE_COLUMNS]

# ── 1. Sliding-window sequences ───────────────────────────────────────────────
def create_sequences(data, raw_target, seq_length=SEQ_LENGTH):
    """
    Create sliding window sequences for multivariate data.
    data: (N, n_features) scaled array
    raw_target: (N,) original unscaled target array (Quantity_Sold)
    """
    X, y, X_orig, y_orig = [], [], [], []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length, 0])  # Quantity_Sold is column 0
        X_orig.append(raw_target[i : i + seq_length])
        y_orig.append(raw_target[i + seq_length])
    return np.array(X), np.array(y), np.array(X_orig), np.array(y_orig)

# ── Target Inverse Scaling Helper ─────────────────────────────────────────────
def inverse_scale_target(scaler, y_scaled):
    """Inverse transforms target predictions back to original Quantity_Sold units."""
    y_scaled_arr = np.array(y_scaled).reshape(-1, 1)
    dummy = np.zeros((len(y_scaled_arr), scaler.n_features_in_))
    dummy[:, 0] = y_scaled_arr.flatten()
    return scaler.inverse_transform(dummy)[:, 0]

# ── 2. Prepare & normalise data ───────────────────────────────────────────────
def prepare_data(df, seq_length=SEQ_LENGTH, train_ratio=0.70, val_ratio=0.15):
    """
    Aggregate to daily multivariate features, chronologically split (Train/Val/Test),
    fit scaler ONLY on training data, and generate sliding window sequences.
    """
    feature_df = construct_daily_features(df)
    values = feature_df.values.astype(float)
    raw_target = values[:, 0]

    N = len(values)
    if N <= seq_length:
        raise ValueError(
            f"Not enough data to train LSTM. Need > {seq_length} days, got {N}."
        )

    n_train = int(N * train_ratio)
    n_val   = int(N * val_ratio)
    n_test  = N - n_train - n_val

    # Fit scaler ONLY on training data partition to prevent data leakage
    scaler = MinMaxScaler()
    scaler.fit(values[:n_train])

    # Transform full sequence using fitted scaler
    scaled = scaler.transform(values)

    # Chronological dataset splits for sequence creation:
    # 1. Train partition
    train_series = scaled[:n_train]
    raw_train_target = raw_target[:n_train]
    X_tr, y_tr, _, _ = create_sequences(train_series, raw_train_target, seq_length)

    # 2. Validation partition (includes history buffer from end of train)
    val_series = scaled[n_train - seq_length : n_train + n_val]
    raw_val_target = raw_target[n_train - seq_length : n_train + n_val]
    X_val, y_val, _, _ = create_sequences(val_series, raw_val_target, seq_length)

    # 3. Test partition (includes history buffer from end of val)
    test_series = scaled[n_train + n_val - seq_length :]
    raw_test_target = raw_target[n_train + n_val - seq_length :]
    X_test, y_test, X_test_orig, y_test_orig = create_sequences(test_series, raw_test_target, seq_length)

    return {
        "scaler": scaler,
        "feature_names": FEATURE_COLUMNS,
        "input_size": len(FEATURE_COLUMNS),
        "X_tr": X_tr,
        "y_tr": y_tr,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "X_test_orig": X_test_orig,
        "y_test_orig": y_test_orig,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test
    }

# ── 3. Evaluation Metrics ─────────────────────────────────────────────────────
def calculate_metrics(y_true, y_pred):
    """Calculate MAE, RMSE, MSE, and MAPE on original scale sales values."""
    mae = float(np.mean(np.abs(y_true - y_pred)))
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))

    # MAPE handling zero or near-zero targets
    mask = np.abs(y_true) > 1e-5
    if np.any(mask):
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)
    else:
        mape = 0.0

    return {
        "mae": mae,
        "rmse": rmse,
        "mse": mse,
        "mape": mape
    }

# ── 4. Model definition ───────────────────────────────────────────────────────
class LSTMModel(nn.Module):
    def __init__(self, input_size=len(FEATURE_COLUMNS), hidden_size=HIDDEN_SIZE, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# ── 5. Train with early stopping ─────────────────────────────────────────────
def train_model(df, epochs=EPOCHS, force_retrain=False):
    """
    Train the multivariate LSTM. If a saved model already exists and force_retrain=False,
    the saved model is loaded instead of retraining.
    """
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    # ── Load existing model if available ──────────────────────────────────────
    if not force_retrain and os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        print("[INFO] Loading saved multivariate LSTM model (use force_retrain=True to retrain)")
        scaler = _load_scaler()
        input_size = getattr(scaler, "n_features_in_", len(FEATURE_COLUMNS))
        model = LSTMModel(input_size=input_size)
        model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
        model.eval()
        return model, scaler

    print("[INFO] Training multivariate LSTM model...")
    set_seed(42)

    # Prepare data & chronological split (70% train, 15% val, 15% test)
    data_dict = prepare_data(df, seq_length=SEQ_LENGTH, train_ratio=0.70, val_ratio=0.15)
    scaler = data_dict["scaler"]
    input_size = data_dict["input_size"]

    X_tr, y_tr = data_dict["X_tr"], data_dict["y_tr"]
    X_val, y_val = data_dict["X_val"], data_dict["y_val"]
    X_test, y_test = data_dict["X_test"], data_dict["y_test"]
    X_test_orig, y_test_orig = data_dict["X_test_orig"], data_dict["y_test_orig"]

    X_tr_t  = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t  = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(-1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(-1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(-1)

    ctx = mlflow.start_run() if mlflow.active_run() is None else contextlib.nullcontext()
    with ctx:
        mlflow.log_param("model_type", "multivariate_lstm")
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("learning_rate", LR)
        mlflow.log_param("hidden_size", HIDDEN_SIZE)
        mlflow.log_param("num_layers", 2)
        mlflow.log_param("dropout", 0.2)
        mlflow.log_param("sequence_length", SEQ_LENGTH)
        mlflow.log_param("optimizer", "Adam")
        mlflow.log_param("feature_count", input_size)
        mlflow.log_param("feature_names", str(FEATURE_COLUMNS))
        mlflow.log_param("train_ratio", 0.70)
        mlflow.log_param("val_ratio", 0.15)
        mlflow.log_param("test_ratio", 0.15)

        model = LSTMModel(input_size=input_size)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=3, factor=0.5
        )

        best_val_loss  = float("inf")
        best_state     = None
        patience_count = 0

        for epoch in range(1, epochs + 1):
            # ── Train ──────────────────────────────────────────────────────────
            model.train()
            optimizer.zero_grad()
            train_loss = criterion(model(X_tr_t), y_tr_t)
            train_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # ── Validate ───────────────────────────────────────────────────────
            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(X_val_t), y_val_t).item()

            scheduler.step(val_loss)

            # Log metrics every epoch to MLflow (step=epoch)
            mlflow.log_metric("train_loss", train_loss.item(), step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)

            # Terminal output every 5 epochs or epoch 1
            if epoch % 5 == 0 or epoch == 1:
                print(f"  Epoch {epoch:>2d}/{epochs}  train={train_loss.item():.5f}  val={val_loss:.5f}")

            # ── Early stopping based on validation loss ─────────────────────────
            if val_loss < best_val_loss:
                best_val_loss  = val_loss
                best_state     = {k: v.clone() for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= PATIENCE:
                    print(f"  [INFO] Early stop at epoch {epoch} (best val loss={best_val_loss:.5f})")
                    break

        # Restore best weights selected on validation set
        if best_state:
            model.load_state_dict(best_state)

        # ── Test Evaluation on Original Sales Units ─────────────────────────
        model.eval()
        with torch.no_grad():
            y_test_pred_scaled = model(X_test_t).numpy().flatten()

        y_test_pred_orig = inverse_scale_target(scaler, y_test_pred_scaled)

        lstm_metrics = calculate_metrics(y_test_orig, y_test_pred_orig)

        # Baselines on the exact same test period
        # 1. Naive baseline (previous day's sales)
        y_naive_orig = X_test_orig[:, -1]
        naive_metrics = calculate_metrics(y_test_orig, y_naive_orig)

        # 2. Moving Average baseline (7-day average sales)
        y_ma_orig = np.mean(X_test_orig, axis=1)
        ma_metrics = calculate_metrics(y_test_orig, y_ma_orig)

        # Log test & baseline metrics to MLflow
        mlflow.log_metric("test_mae", lstm_metrics["mae"])
        mlflow.log_metric("test_rmse", lstm_metrics["rmse"])
        mlflow.log_metric("test_mse", lstm_metrics["mse"])
        mlflow.log_metric("test_mape", lstm_metrics["mape"])

        mlflow.log_metric("naive_mae", naive_metrics["mae"])
        mlflow.log_metric("naive_rmse", naive_metrics["rmse"])
        mlflow.log_metric("naive_mse", naive_metrics["mse"])
        mlflow.log_metric("naive_mape", naive_metrics["mape"])

        mlflow.log_metric("moving_avg_mae", ma_metrics["mae"])
        mlflow.log_metric("moving_avg_rmse", ma_metrics["rmse"])
        mlflow.log_metric("moving_avg_mse", ma_metrics["mse"])
        mlflow.log_metric("moving_avg_mape", ma_metrics["mape"])

        print(f"\n--- Original-Scale Evaluation (Quantity_Sold) ---")
        print(f"  Naive (Previous Day)   : MAE={naive_metrics['mae']:.2f}, RMSE={naive_metrics['rmse']:.2f}, MAPE={naive_metrics['mape']:.2f}%")
        print(f"  Moving Avg (7-Day)     : MAE={ma_metrics['mae']:.2f}, RMSE={ma_metrics['rmse']:.2f}, MAPE={ma_metrics['mape']:.2f}%")
        print(f"  Multivariate LSTM      : MAE={lstm_metrics['mae']:.2f}, RMSE={lstm_metrics['rmse']:.2f}, MAPE={lstm_metrics['mape']:.2f}%")

        # ── Save model weights & fitted scaler locally ──────────────────────────
        torch.save(model.state_dict(), MODEL_PATH)
        _save_scaler(scaler)
        print(f"  [INFO] Model saved -> {MODEL_PATH}")

        # ── Log model artifact to MLflow ──────────────────────────────────────
        input_example = torch.randn(1, SEQ_LENGTH, input_size)
        mlflow.pytorch.log_model(
            model,
            name="lstm_model",
            input_example=input_example,
            serialization_format="pickle"
        )

    model.eval()
    return model, scaler

# ── 6. Predict ────────────────────────────────────────────────────────────────
def predict_future(model, scaler, df, seq_length=SEQ_LENGTH):
    """Use the last `seq_length` days of multivariate features to predict the next day using fitted scaler."""
    feature_df = construct_daily_features(df)
    if len(feature_df) < seq_length:
        raise ValueError(f"Need at least {seq_length} days of data to predict.")

    last_seq_raw = feature_df.values[-seq_length:].astype(float)
    scaled_seq = scaler.transform(last_seq_raw)
    tensor = torch.tensor(scaled_seq, dtype=torch.float32).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        pred_scaled = model(tensor).item()

    # Inverse-transform back to real units
    prediction = inverse_scale_target(scaler, [pred_scaled])[0]
    return float(prediction)

# ── 7. Prediction range (heuristic UI margin) ───────────────────────────────
def prediction_with_range(model, scaler, df, seq_length=SEQ_LENGTH, margin=0.10):
    """
    Returns (prediction, lower_bound, upper_bound).
    Uses a ±10% margin as a simple heuristic prediction range.
    Note: This is a fixed UI margin for dashboard display, not a statistical confidence interval.
    """
    pred  = predict_future(model, scaler, df, seq_length)
    lower = pred * (1 - margin)
    upper = pred * (1 + margin)
    return pred, lower, upper

# ── 8. Public API ─────────────────────────────────────────────────────────────
def run_lstm(df, force_retrain=False):
    """
    Full pipeline. Returns predicted next-day sales as a float.
    Loads saved model if available; trains only when requested or missing.
    """
    model, scaler = train_model(df, force_retrain=force_retrain)
    prediction    = predict_future(model, scaler, df)
    return prediction

def run_lstm_with_range(df, force_retrain=False):
    """Returns (prediction, lower, upper) for dashboard range display."""
    model, scaler = train_model(df, force_retrain=force_retrain)
    return prediction_with_range(model, scaler, df)

# ── 9. Scaler helpers ─────────────────────────────────────────────────────────
def _save_scaler(scaler):
    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)

def _load_scaler():
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler file not found at {SCALER_PATH}")
    try:
        return joblib.load(SCALER_PATH)
    except Exception:
        # Fallback for legacy npy array format
        arr    = np.load(SCALER_PATH, allow_pickle=True)
        scaler = MinMaxScaler()
        scaler.fit(arr[0].reshape(-1, 1))          # sets internal state
        scaler.data_min_  = arr[0]
        scaler.data_max_  = arr[1]
        scaler.data_range_ = arr[1] - arr[0]
        scaler.scale_      = 1.0 / scaler.data_range_
        scaler.min_        = -scaler.data_min_ * scaler.scale_
        scaler.n_features_in_ = 1
        scaler.n_samples_seen_ = 1
        return scaler

# ── 10. Test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from utils.preprocessing import preprocess_data

    df = preprocess_data()
    model, scaler = train_model(df, force_retrain=True)
    pred, lo, hi = prediction_with_range(model, scaler, df)

    print(f"\nNext-Day Sales Prediction : {pred:.1f} units")
    print(f"   Prediction range (+/-10%)   : {lo:.1f} - {hi:.1f} units")
