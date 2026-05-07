from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent

DATA_PATH = PROJECT_DIR / "data" / "insurance.csv"
ARTIFACT_DIR = BASE_DIR / "model_artifacts"
PLOT_DIR = ARTIFACT_DIR / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def save_age_charges_by_smoker_plot(df: pd.DataFrame):
    smokers = df[df["smoker"] == "yes"]
    non_smokers = df[df["smoker"] == "no"]

    plt.figure(figsize=(10, 6))

    plt.scatter(non_smokers["age"], non_smokers["charges"], label="Non-smoker")

    plt.scatter(smokers["age"], smokers["charges"], label="Smoker")

    plt.xlabel("Age")
    plt.ylabel("Charges")
    plt.title("Charges by Age and Smoking Status")
    plt.legend()
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "age_charges_by_smoker.png")
    plt.close()


def save_bmi_charges_by_smoker_plot(df: pd.DataFrame):
    smokers = df[df["smoker"] == "yes"]
    non_smokers = df[df["smoker"] == "no"]

    plt.figure(figsize=(10, 6))

    plt.scatter(non_smokers["bmi"], non_smokers["charges"], label="Non-smoker")

    plt.scatter(smokers["bmi"], smokers["charges"], label="Smoker")

    plt.xlabel("BMI")
    plt.ylabel("Charges")
    plt.title("Charges by BMI and Smoking Status")
    plt.legend()
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "bmi_charges_by_smoker.png")
    plt.close()


def save_children_boxplot(df: pd.DataFrame):
    df.boxplot(column="charges", by="children", figsize=(10, 6))

    plt.suptitle("")
    plt.title("Charges by Number of Children")
    plt.xlabel("Children")
    plt.ylabel("Charges")
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "children_boxplot.png")
    plt.close()


def save_region_boxplot(df: pd.DataFrame):
    df.boxplot(column="charges", by="region", figsize=(10, 6))

    plt.suptitle("")
    plt.title("Charges by Region")
    plt.xlabel("Region")
    plt.ylabel("Charges")
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "region_boxplot.png")
    plt.close()


def save_feature_importance_plot():
    path = ARTIFACT_DIR / "feature_importance.json"

    importance_df = pd.read_json(path)

    plt.figure(figsize=(10, 6))

    plt.barh(importance_df["feature"], importance_df["importance"])

    plt.gca().invert_yaxis()

    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Feature Importance")
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "feature_importance.png")
    plt.close()


def main():
    df = load_data()

    save_age_charges_by_smoker_plot(df)
    save_bmi_charges_by_smoker_plot(df)
    save_children_boxplot(df)
    save_region_boxplot(df)
    save_feature_importance_plot()

    print("Plots generated")


if __name__ == "__main__":
    main()
