import pandas as pd
import joblib
from sklearn.metrics import classification_report
import yaml

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def evaluate():
    config = load_config()
    df = pd.read_csv(config["data"]["processed_path"])

    X = df.drop(columns=["Risk_Level", "Patient_ID"])
    y = df["Risk_Level"]

    X = pd.get_dummies(X)

    model = joblib.load(config["model"]["model_path"])
    predictions = model.predict(X)

    print(classification_report(y, predictions))

if __name__ == "__main__":
    evaluate()