import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")

run_id = "96047e4a892b4fa98e2ab3707143506f"

model_uri = f"runs:/{run_id}/lstm_model"

result = mlflow.register_model(
    model_uri=model_uri,
    name="AutoMartAI-LSTM"
)

print("Registered model:", result.name)
print("Model version:", result.version)