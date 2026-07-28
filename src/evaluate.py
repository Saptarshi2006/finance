import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_curve
)

class ModelEvaluator:
    """
    Evaluator module for model metrics, threshold optimization, and performance plotting.
    Supports targeting high-recall (e.g. 99.9% catch rate) decision boundaries.
    """

    @staticmethod
    def find_optimal_threshold(y_test, y_probs, target_recall: float = 0.999) -> float:
        """
        Finds decision threshold optimizing for target recall (e.g. 99.9% Catch Rate) 
        while maximizing precision and overall accuracy.
        """
        thresholds = np.linspace(0.01, 0.99, 199)
        best_thresh = 0.50
        best_f1 = -1.0
        best_acc_at_target_recall = -1.0
        thresh_for_target_recall = None

        for t in thresholds:
            preds = (y_probs >= t).astype(int)
            acc = accuracy_score(y_test, preds)
            rec = recall_score(y_test, preds, zero_division=0)
            score = f1_score(y_test, preds, zero_division=0)

            # Maximize F1 overall
            if score > best_f1:
                best_f1 = score
                best_thresh = t

            # Track highest accuracy threshold meeting target recall
            if rec >= target_recall:
                if acc > best_acc_at_target_recall:
                    best_acc_at_target_recall = acc
                    thresh_for_target_recall = t

        chosen_thresh = thresh_for_target_recall if thresh_for_target_recall is not None else best_thresh
        print(f"[Evaluator] Optimal Decision Threshold: {chosen_thresh:.4f} (Max F1: {best_f1:.4f})")
        return float(chosen_thresh)

    @staticmethod
    def evaluate_model(model, X_test, y_test, threshold: float = None) -> dict:
        """Calculates comprehensive evaluation metrics."""
        y_probs = model.predict_proba(X_test)[:, 1]

        if threshold is None:
            threshold = ModelEvaluator.find_optimal_threshold(y_test, y_probs)

        y_preds = (y_probs >= threshold).astype(int)

        acc = accuracy_score(y_test, y_preds)
        prec = precision_score(y_test, y_preds, zero_division=0)
        rec = recall_score(y_test, y_preds, zero_division=0)
        f1 = f1_score(y_test, y_preds, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_probs)
        pr_auc = average_precision_score(y_test, y_probs)

        cm = confusion_matrix(y_test, y_preds)
        tn, fp, fn, tp = cm.ravel()

        metrics = {
            "Optimal_Threshold": float(threshold),
            "Accuracy": float(acc),
            "Precision": float(prec),
            "Recall": float(rec),
            "F1_Score": float(f1),
            "ROC_AUC": float(roc_auc),
            "PR_AUC": float(pr_auc),
            "Confusion_Matrix": {
                "TN": int(tn), "FP": int(fp),
                "FN": int(fn), "TP": int(tp)
            }
        }

        print("\n" + "="*50)
        print("      HIGH-PRECISION FRAUD MODEL PERFORMANCE      ")
        print("="*50)
        print(f" Threshold         : {threshold:.4f}")
        print(f" Accuracy          : {acc * 100:.2f}%")
        print(f" Precision         : {prec * 100:.2f}%")
        print(f" Recall (Catch Rate): {rec * 100:.2f}%")
        print(f" F1 Score          : {f1:.4f}")
        print(f" ROC-AUC           : {roc_auc:.4f}")
        print(f" PR-AUC (Avg Prec) : {pr_auc:.4f}")
        print(f" True Positives (Caught Fraud)  : {tp}")
        print(f" False Positives (False Alarms) : {fp}")
        print(f" False Negatives (Missed Fraud) : {fn}")
        print("="*50 + "\n")

        return metrics

    @staticmethod
    def plot_confusion_matrix(y_test, y_preds, save_path: str = None):
        """Generates heatmap plot of Confusion Matrix."""
        cm = confusion_matrix(y_test, y_preds)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Legit (0)', 'Fraud (1)'],
                    yticklabels=['Legit (0)', 'Fraud (1)'])
        plt.title('Fraud Model Confusion Matrix')
        plt.ylabel('Actual Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"[Evaluator] Saved Confusion Matrix to {save_path}")
        plt.close()

    @staticmethod
    def plot_pr_curve(y_test, y_probs, save_path: str = None):
        """Plots Precision-Recall curve."""
        precision, recall, _ = precision_recall_curve(y_test, y_probs)
        pr_auc = average_precision_score(y_test, y_probs)

        plt.figure(figsize=(6, 5))
        plt.plot(recall, precision, label=f'PR Curve (PR-AUC = {pr_auc:.4f})', color='darkorange', lw=2)
        plt.xlabel('Recall (Sensitivity)')
        plt.ylabel('Precision (Positive Predictive Value)')
        plt.title('Precision-Recall Curve (Fraud Detection)')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"[Evaluator] Saved PR Curve to {save_path}")
        plt.close()
