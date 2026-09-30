import mlflow
import torch

mlflow.set_tracking_uri("http://127.0.0.1:5000")

MODEL_NAME = "AutoMartAI-LSTM"
MODEL_VERSION = "1"

model_uri = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

print(f"Loading: {model_uri}")

model = mlflow.pytorch.load_model(model_uri)

model.eval()

print("✓ Model loaded successfully")
print("Model:", model)

input_example = torch.randn(1, 7, 1)

with torch.no_grad():
    prediction = model(input_example)

print("Input shape:", input_example.shape)
print("Prediction:", prediction)
print("Prediction shape:", prediction.shape)