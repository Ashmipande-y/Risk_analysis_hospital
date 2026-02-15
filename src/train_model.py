import pandas as pd
import yaml
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def train():
    config = load_config()
    df = pd.read_csv(config["data"]["processed_path"])

    X = df.drop(columns=["Risk_Level", "Patient_ID"])
    y = df["Risk_Level"]

    X = pd.get_dummies(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["model"]["test_size"],
        random_state=config["model"]["random_state"]
    )

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    joblib.dump(model, config["model"]["model_path"])
    print("Model trained and saved.")

if __name__ == "__main__":
    train()