import os
import mlflow.pyfunc


MODEL_URI = os.getenv("MODEL_URI")


def load_model():
    if not MODEL_URI:
        raise ValueError("MODEL_URI environment variable is not set")

    print(f"Loading model from: {MODEL_URI}")
    model = mlflow.pyfunc.load_model(MODEL_URI)
    print("Model loaded successfully")

    return model