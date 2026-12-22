
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(exist_ok=True)

LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]


def evaluate_models(models, X_test, y_test):

    results = []

    for name, model in models.items():

        print("\n------------------------------")
        print("Evaluating:", name)
        print("------------------------------")

        start = time.time()

        predictions = model.predict(X_test)

        evaluation_time = time.time() - start

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test, predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test, predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            labels=LABELS,
            zero_division=0
        ))

        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("Macro F1:", round(f1, 4))
        print("Evaluation Time:", round(evaluation_time, 2), "seconds")

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=LABELS
        )

        plt.figure(figsize=(8, 6))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=LABELS,
            yticklabels=LABELS
        )

        plt.title(name + " Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.tight_layout()

        plt.savefig(
            RESULT_DIR / f"{name}_confusion_matrix.png"
        )

        plt.close()

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "Macro_F1": f1,
            "Evaluation_Time": evaluation_time
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULT_DIR / "model_comparison.csv",
        index=False
    )

    print("\n========== FINAL COMPARISON ==========")
    print(results_df.to_string(index=False))

    print("\nEvaluation completed successfully!")

    return results_df
