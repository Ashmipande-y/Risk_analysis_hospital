import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def preprocess():
    config = load_config()
    
    # Load raw dataset
    df = pd.read_csv(config["data"]["raw_path"])
    
    # Keep Patient_ID for reference but drop from features
    patient_ids = df["Patient_ID"]
    df = df.drop(columns=["Patient_ID", "Explanation"], errors="ignore")
    
    # Remove corrupted rows for Blood Pressure
    df = df[df["Blood_Pressure"].astype(str).str.contains("/")]
    
    # Split Blood Pressure
    bp_split = df["Blood_Pressure"].str.split("/", expand=True)
    df["Systolic_BP"] = bp_split[0].astype(int)
    df["Diastolic_BP"] = bp_split[1].astype(int)
    df = df.drop(columns=["Blood_Pressure"])
    
    # Fill missing Pre_Existing_Conditions
    df["Pre_Existing_Conditions"] = df["Pre_Existing_Conditions"].fillna("None")
    
    # Map Risk_Level including Very High
    risk_mapping = {"Low": 0, "Medium": 1, "High": 2, "Very High": 3}
    df["Risk_Level"] = df["Risk_Level"].map(risk_mapping)
    
    # Ensure Abnormal_Vitals_Flag is numeric
    df["Abnormal_Vitals_Flag"] = df["Abnormal_Vitals_Flag"].astype(int)
    
    # --- Multi-label encoding for Symptoms ---
    df["Symptoms"] = df["Symptoms"].apply(lambda x: [s.strip() for s in x.split(",")])
    mlb_symptoms = MultiLabelBinarizer()
    symptoms_encoded = pd.DataFrame(
        mlb_symptoms.fit_transform(df["Symptoms"]),
        columns=[f"Symptom_{s}" for s in mlb_symptoms.classes_]
    )
    
    # Multi-label encoding for Pre_Existing_Conditions
    df["Pre_Existing_Conditions"] = df["Pre_Existing_Conditions"].apply(lambda x: [s.strip() for s in x.split(",")])
    mlb_conditions = MultiLabelBinarizer()
    conditions_encoded = pd.DataFrame(
        mlb_conditions.fit_transform(df["Pre_Existing_Conditions"]),
        columns=[f"Condition_{s}" for s in mlb_conditions.classes_]
    )
    
    # One-hot encode categorical columns
    df = pd.get_dummies(
        df,
        columns=["Gender", "Recommended_Department", "Triage_Category"],
        drop_first=True
    )
    
    # Drop original multi-label columns
    df = df.drop(columns=["Symptoms", "Pre_Existing_Conditions"])
    
    # Concatenate encoded multi-label features
    df = pd.concat([df, symptoms_encoded, conditions_encoded], axis=1)
    
    # --- Feature scaling for numeric columns ---
    numeric_cols = ["Age", "Systolic_BP", "Diastolic_BP", "Heart_Rate", "Temperature", "Priority_Score"]
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    
    # Optional: attach Patient_ID back for reference (not used for training)
    df.insert(0, "Patient_ID", patient_ids)
    
    # Save processed CSV
    df.to_csv(config["data"]["processed_path"], index=False)
    print(f"Preprocessing completed. Patient count: {len(df)}")

if __name__ == "__main__":
    preprocess()