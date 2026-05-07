from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "model_artifacts"

model = joblib.load(ARTIFACT_DIR / "model.joblib")
columns = joblib.load(ARTIFACT_DIR / "columns.joblib")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["obese"] = (df["bmi"] >= 30).astype(int)

    df["high_bmi_smoker"] = ((df["bmi"] >= 30) & (df["smoker"] == "yes")).astype(int)

    df["senior_smoker"] = ((df["age"] >= 50) & (df["smoker"] == "yes")).astype(int)

    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[0, 18.5, 25, 30, 100],
        labels=["underweight", "normal", "overweight", "obese"],
    )

    return df


def predict_risk(data: dict) -> dict:
    input_df = pd.DataFrame([data])

    input_df = add_features(input_df)

    input_df = pd.get_dummies(input_df, drop_first=True)

    input_df = input_df.reindex(columns=columns, fill_value=0)

    probability = float(model.predict_proba(input_df)[0][1])
    prediction = int(model.predict(input_df)[0])

    risk_category = "High Risk" if prediction == 1 else "Low Risk"

    return {"risk_category": risk_category, "probability": probability}
