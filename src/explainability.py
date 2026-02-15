import shap
import joblib
import pandas as pd
import yaml

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def explain():
    config = load_config()
    df = pd.read_csv(config["data"]["processed_path"])

    X = df.drop(columns=["Risk_Level", "Patient_ID"])
    X = pd.get_dummies(X)

    model = joblib.load(config["model"]["model_path"])
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    shap.summary_plot(shap_values, X)

if __name__ == "__main__":
    explain()