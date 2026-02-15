import os
import joblib
import pandas as pd
import yaml

# Project root
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_model():
    config_path = os.path.join(BASE_DIR, "config.yaml")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    model_path = os.path.join(BASE_DIR, config["model"]["model_path"])

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")

    return joblib.load(model_path)


def predict(data: dict):

    model = load_model()

    df = pd.DataFrame([data])

    # If model is pipeline → just predict
    try:
        return model.predict(df)[0]
    except Exception:
        pass

    # If model requires fixed columns
    if hasattr(model, "feature_names_in_"):
        df = df.reindex(columns=model.feature_names_in_, fill_value=0)
        return model.predict(df)[0]

    raise ValueError("Unsupported model format")
