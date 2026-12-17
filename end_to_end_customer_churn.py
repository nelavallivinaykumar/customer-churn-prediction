"""Serve the dashboard in Streamlit or train eight models from the command line.

Streamlit Cloud can point to this file or directly to app.py.
For training, install requirements-train.txt and run
python end_to_end_customer_churn.py. Add --plots for diagnostic charts.
Original notebook: https://colab.research.google.com/drive/127dHKlMVe-0zp8jwl9cIZr7BCi7eXOL5
"""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "customer_churn_dataset.csv"
MODEL_FILE = ROOT / "churn_model.pkl"


def make_preprocessor():
    """Keep the original nine features and learn all encodings on training rows."""
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categories = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    )
    # OrdinalEncoder keeps a separate category mapping for each column.
    # Support-call counts stay in their original units.
    return ColumnTransformer(
        [
            ("profile", numeric, ["Age", "Tenure_Months"]),
            ("categories", categories, [
                "ContractType", "InternetService", "TechSupport", "PaymentMethod",
            ]),
            ("charges", clone(numeric), ["MonthlyCharges", "TotalCharges"]),
            ("support", SimpleImputer(strategy="median"), ["NumSupportCalls"]),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def candidate_models():
    # The bundled Gradient Boosting pipeline only needs scikit-learn at inference.
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=2),
        "LightGBM": LGBMClassifier(random_state=42, verbose=-1, n_jobs=2),
    }


def show_plots(df, matrices):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.countplot(data=df, x="Churn", hue="Churn", palette="Set2", legend=False, ax=axes[0])
    axes[0].set_title("Customer churn")
    for ax, column in zip(axes[1:], ["MonthlyCharges", "TotalCharges"]):
        sns.boxplot(data=df, y=column, ax=ax, color="salmon")
        ax.set_title(column)
    fig.tight_layout()

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, (name, matrix) in zip(axes.flat, matrices.items()):
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    plt.show()


def main(plots=False):
    # 1. Inspect and clean the data. Customer IDs are identifiers, not predictors.
    df = pd.read_csv(DATA_FILE)
    df.info()
    print(df.describe().to_string())
    print("Missing values by column\n", df.isna().sum())
    print("Duplicate rows removed", int(df.duplicated().sum()))
    df = df.drop_duplicates().dropna(subset=["Churn"])
    print(df["Churn"].value_counts())

    # 2. The fitted label encoder maps No to 0 and Yes to 1 for all classifiers.
    target_encoder = LabelEncoder().fit(["No", "Yes"])
    X = df.drop(columns=["CustomerID", "Churn"])
    y = target_encoder.transform(df["Churn"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Split before fitting imputers, scalers and categorical encoders.
    # Each pipeline receives the same raw columns as the Streamlit form.
    results = []
    trained = {}
    matrices = {}
    for name, classifier in candidate_models().items():
        pipeline = Pipeline([
            ("preprocess", make_preprocessor()),
            ("classifier", classifier),
        ])
        pipeline.fit(X_train, y_train)
        trained[name] = pipeline
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        matrices[name] = confusion_matrix(y_test, predictions)
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
        })
        print(f"Trained {name}")

    # 4. Select by held-out accuracy, then save the entire fitted pipeline.
    scores = pd.DataFrame(results).sort_values(
        "Accuracy", ascending=False, kind="stable", ignore_index=True
    ).round(3)
    best_name = scores.iloc[0]["Model"]
    best_model = trained[best_name]
    print(scores.to_string(index=False))
    print(f"Best model  {best_name}")
    print(f"Training accuracy  {best_model.score(X_train, y_train):.3f}")
    print(f"Holdout accuracy  {best_model.score(X_test, y_test):.3f}")
    print(classification_report(y_test, best_model.predict(X_test), target_names=["No Churn", "Churn"]))

    artifact = {
        "format_version": 2,
        "model": best_model,
        "model_name": best_name,
        "target_encoder": target_encoder,
        "results_table": scores,
    }
    temporary = MODEL_FILE.with_suffix(".pkl.tmp")
    with temporary.open("wb") as file:
        pickle.dump(artifact, file, protocol=5)
    temporary.replace(MODEL_FILE)
    print(f"Saved {MODEL_FILE}")
    if plots:
        show_plots(df, matrices)


if __name__ == "__main__":
    from streamlit import runtime

    if runtime.exists():
        # Execute the dashboard on every Streamlit rerun, including form submissions.
        from runpy import run_path

        run_path(str(ROOT / "app.py"))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--plots", action="store_true", help="Show exploratory and evaluation charts.")
        main(plots=parser.parse_args().plots)
