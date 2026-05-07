import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent

DATA_PATH = PROJECT_DIR / "data" / "insurance.csv"
ARTIFACT_DIR = BASE_DIR / "model_artifacts"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def get_bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "underweight"
    if bmi < 25:
        return "normal"
    if bmi < 30:
        return "overweight"
    return "obese"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    threshold = df["charges"].median()

    df["high_risk"] = (df["charges"] > threshold).astype(int)

    df["obese"] = (df["bmi"] >= 30).astype(int)

    df["high_bmi_smoker"] = ((df["bmi"] >= 30) & (df["smoker"] == "yes")).astype(int)

    df["senior_smoker"] = ((df["age"] >= 50) & (df["smoker"] == "yes")).astype(int)

    df["bmi_category"] = df["bmi"].apply(get_bmi_category)
    return df


def prepare_data(df: pd.DataFrame):
    features = [
        "age",
        "bmi",
        "children",
        "sex",
        "smoker",
        "region",
        "obese",
        "high_bmi_smoker",
        "bmi_category",
        "senior_smoker",
    ]

    X = df[features]
    y = df["high_risk"]

    X = pd.get_dummies(X, drop_first=True)

    return X, y


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def save_feature_importance(model, columns):
    importance_df = pd.DataFrame({"feature": columns, "importance": model.feature_importances_})

    importance_df = importance_df.sort_values(by="importance", ascending=False)

    path = ARTIFACT_DIR / "feature_importance.json"

    importance_df.to_json(path, orient="records", indent=4)


def main():
    df = load_data()
    df = add_features(df)

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = train_model(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    joblib.dump(model, ARTIFACT_DIR / "model.joblib")
    joblib.dump(list(X.columns), ARTIFACT_DIR / "columns.joblib")

    with open(ARTIFACT_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    save_feature_importance(model, X.columns)

    print("Training finished")
    print("Accuracy:", metrics["accuracy"])
    print("ROC-AUC:", metrics["roc_auc"])


if __name__ == "__main__":
    main()
