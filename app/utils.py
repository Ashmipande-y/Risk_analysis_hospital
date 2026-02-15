def risk_label(prediction):
    mapping = {0: "Low", 1: "Medium", 2: "High"}
    return mapping.get(prediction, "Unknown")