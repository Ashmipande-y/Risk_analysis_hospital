import pandas as pd

def add_features(df):
    df["Elderly_Flag"] = df["Age"].apply(lambda x: 1 if x > 60 else 0)
    df["High_BP_Flag"] = df["Blood Pressure"].apply(
        lambda x: 1 if int(x.split("/")[0]) > 140 else 0
    )
    df["High_HeartRate_Flag"] = df["Heart Rate"].apply(
        lambda x: 1 if x > 100 else 0
    )
    return df
