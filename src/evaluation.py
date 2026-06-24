from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import BEST_MODEL_FILE, FIGURES_DIR, MODELS_DIR, REPORTS_DIR, ensure_directories


class Evaluator:
    """Evaluate trained models and save reports, figures, and the best model."""

    def evaluate_models(self, models, X_validation, y_validation, X_test, y_test):
        ensure_directories()
        rows = []
        for name, model in models.items():
            metrics = self._calculate_metrics(model, X_validation, y_validation)
            metrics["model"] = name
            rows.append(metrics)

        comparison = pd.DataFrame(rows).sort_values(by="f1", ascending=False)
        comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

        best_name = comparison.iloc[0]["model"]
        best_model = models[best_name]
        test_metrics = self._calculate_metrics(best_model, X_test, y_test)

        with open(REPORTS_DIR / "best_model_metrics.json", "w", encoding="utf-8") as file:
            json.dump({"best_model": best_name, **test_metrics}, file, indent=4)

        y_pred = best_model.predict(X_test)
        with open(REPORTS_DIR / "classification_report.txt", "w", encoding="utf-8") as file:
            file.write(f"Best model: {best_name}\n\n")
            file.write(classification_report(y_test, y_pred, target_names=["Abnormal", "Normal"]))

        self._save_confusion_matrix(best_model, X_test, y_test)
        self._save_roc_curve(best_model, X_test, y_test)

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, BEST_MODEL_FILE)
        return best_name, test_metrics

    def _calculate_metrics(self, model, X, y):
        y_pred = model.predict(X)
        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, zero_division=0),
            "recall": recall_score(y, y_pred, zero_division=0),
            "f1": f1_score(y, y_pred, zero_division=0),
        }
        try:
            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X)[:, 1]
            else:
                y_score = model.decision_function(X)
            metrics["roc_auc"] = roc_auc_score(y, y_score)
        except Exception:
            metrics["roc_auc"] = None
        return metrics

    def _save_confusion_matrix(self, model, X_test, y_test):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Abnormal", "Normal"])
        display.plot(cmap="Blues")
        plt.title("Confusion Matrix - Best Model")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "confusion_matrix_best_model.png", dpi=150)
        plt.close()

    def _save_roc_curve(self, model, X_test, y_test):
        try:
            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X_test)[:, 1]
            else:
                y_score = model.decision_function(X_test)
            fpr, tpr, _ = roc_curve(y_test, y_score)
            auc = roc_auc_score(y_test, y_score)
            plt.figure(figsize=(6, 5))
            sns.lineplot(x=fpr, y=tpr, label=f"ROC AUC = {auc:.3f}")
            plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("ROC Curve - Best Model")
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / "roc_curve_best_model.png", dpi=150)
            plt.close()
        except Exception:
            print("ROC curve could not be generated for the best model.")

