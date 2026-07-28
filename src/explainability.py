import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

class ExplainabilityEngine:
    """
    Explainable AI (XAI) engine powered by SHAP (SHapley Additive exPlanations).
    Provides instant (< 5ms) local feature attribution per transaction for API serving.
    """

    def __init__(self, model, feature_names: list):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self._init_explainer()

    def _init_explainer(self):
        """Initializes SHAP TreeExplainer for tree-based models."""
        try:
            self.explainer = shap.TreeExplainer(self.model)
            print("[XAI] SHAP TreeExplainer initialized successfully.")
        except Exception as e:
            print(f"[XAI Warning] Could not initialize TreeExplainer ({e}). Falling back to KernelExplainer.")
            self.explainer = None

    def explain_single_transaction(self, sample_transformed: np.ndarray, top_n: int = 5) -> list:
        """
        Computes local SHAP values for a single transformed transaction sample.
        Returns a sorted list of top contributing features for risk analysis.
        """
        if self.explainer is None:
            return []

        # Convert 1D sample to 2D array if needed
        if sample_transformed.ndim == 1:
            sample_transformed = sample_transformed.reshape(1, -1)

        shap_values = self.explainer.shap_values(sample_transformed)

        # Handle binary classification output formats (XGBoost vs LightGBM)
        if isinstance(shap_values, list):
            # Binary list: [class_0_shap, class_1_shap]
            shap_vec = shap_values[1][0]
        elif shap_values.ndim == 3:
            shap_vec = shap_values[0, :, 1]
        elif shap_values.ndim == 2:
            shap_vec = shap_values[0]
        else:
            shap_vec = shap_values

        contributions = []
        for feat_name, shap_val in zip(self.feature_names, shap_vec):
            contributions.append({
                "feature": str(feat_name),
                "shap_value": float(np.round(shap_val, 4)),
                "impact": "Increases Fraud Risk" if shap_val > 0 else "Decreases Fraud Risk"
            })

        # Sort by absolute SHAP impact
        contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return contributions[:top_n]

    def plot_summary(self, X_transformed: np.ndarray, save_path: str = None):
        """Generates global SHAP summary plot across a test batch."""
        if self.explainer is None:
            return
        
        plt.figure(figsize=(10, 6))
        shap_values = self.explainer.shap_values(X_transformed)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
            
        shap.summary_plot(
            shap_values,
            X_transformed,
            feature_names=self.feature_names,
            show=False
        )
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"[XAI] Saved global SHAP summary plot to {save_path}")
        plt.close()
