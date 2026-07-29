"""
Reference Model Serving Script for FastAPI Backend Team
-------------------------------------------------------
Demonstrates how the FastAPI backend loads:
1. `models/fraud_model_pipeline.joblib` -> POST /predict (Transaction Fraud)
2. `models/phishing_model.joblib`       -> POST /predict_text (SMS/Email Phishing Scams)
"""

import os
import joblib
import pandas as pd
import numpy as np
import shap
from src.data_loader import DataLoader

class IntegratedFraudAIService:
    """Production Inference Service supporting both Tabular Fraud & Text Phishing engines."""

    def __init__(self, tabular_artifact: str = "models/fraud_model_pipeline.joblib",
                 nlp_artifact: str = "models/phishing_model.joblib"):
        
        # 1. Load Tabular Transaction Fraud Pipeline
        if os.path.exists(tabular_artifact):
            print(f"[Serving] Loading Tabular Transaction Model from '{tabular_artifact}'...")
            payload = joblib.load(tabular_artifact)
            self.model = payload["model"]
            self.preprocessor = payload["preprocessor"]
            self.feature_names = payload["feature_names"]
            self.metadata = payload.get("metadata", {})
            self.loader = DataLoader()

            tree_model = self.model.named_estimators_['xgb'] if hasattr(self.model, 'named_estimators_') else (self.model.model if hasattr(self.model, 'model') else self.model)
            try:
                self.explainer = shap.TreeExplainer(tree_model)
                print("[Serving] SHAP TreeExplainer initialized for Tabular Model.")
            except Exception as e:
                print(f"[Serving Warning] SHAP initialization fallback: {e}")
                self.explainer = None
        else:
            print(f"[Serving Warning] Tabular artifact not found at {tabular_artifact}")
            self.model = None

        # 2. Load NLP Text Phishing Detector
        if os.path.exists(nlp_artifact):
            print(f"[Serving] Loading NLP Phishing Model from '{nlp_artifact}'...")
            self.phishing_detector = joblib.load(nlp_artifact)
            print("[Serving] NLP Phishing Detector initialized.")
        else:
            print(f"[Serving Warning] NLP Phishing artifact not found at {nlp_artifact}")
            self.phishing_detector = None

    def predict_transaction(self, transaction_dict: dict, threshold: float = None) -> dict:
        """Endpoint for POST /predict (Tabular Financial Transaction Risk)."""
        if self.model is None:
            raise RuntimeError("Tabular fraud model is not loaded.")

        if threshold is None:
            threshold = self.metadata.get("Optimal_Threshold", 0.01)

        df_raw = pd.DataFrame([transaction_dict])
        df_engineered = self.loader.apply_feature_engineering(df_raw)

        for col in ["Transaction_ID", "Customer_ID", "id", "Transaction_Time", "Transaction_Location"]:
            if col in df_engineered.columns:
                df_engineered = df_engineered.drop(columns=[col])

        X_trans = self.preprocessor.transform(df_engineered)
        probs = self.model.predict_proba(X_trans)[0]
        fraud_prob = float(probs[1])
        is_fraud = bool(fraud_prob >= threshold)

        top_risk_factors = []
        if self.explainer is not None:
            shap_vals = self.explainer.shap_values(X_trans)
            if isinstance(shap_vals, list):
                shap_vec = shap_vals[1][0]
            elif shap_vals.ndim == 3:
                shap_vec = shap_vals[0, :, 1]
            elif shap_vals.ndim == 2:
                shap_vec = shap_vals[0]
            else:
                shap_vec = shap_vals

            factors = []
            for name, val in zip(self.feature_names, shap_vec):
                factors.append({
                    "feature": str(name),
                    "impact_score": float(np.round(val, 4)),
                    "risk_direction": "Increases Fraud Risk" if val > 0 else "Decreases Fraud Risk"
                })
            factors.sort(key=lambda x: x["impact_score"], reverse=True)
            top_risk_factors = factors[:3]

        return {
            "fraud_probability": float(np.round(fraud_prob, 4)),
            "is_fraud": is_fraud,
            "decision_threshold": float(threshold),
            "risk_level": "HIGH" if fraud_prob >= 0.7 else ("MEDIUM" if fraud_prob >= 0.3 else "LOW"),
            "top_risk_factors": top_risk_factors
        }

    def predict_text_scam(self, text: str) -> dict:
        """Endpoint for POST /predict_text (SMS / Email / Phishing Text Scam Detection)."""
        if self.phishing_detector is None:
            raise RuntimeError("NLP Phishing model is not loaded.")

        return self.phishing_detector.predict(text)


# Quick Demonstration Execution
if __name__ == "__main__":
    print("\n" + "="*60)
    print("      FASTAPI DUAL-ENGINE MODEL SERVING DEMO")
    print("="*60)
    
    service = IntegratedFraudAIService()

    # 1. Test Tabular Transaction Fraud API
    print("\n--- [DEMO 1: POST /predict - Transaction Fraud API] ---")
    sample_transaction = {
        "Transaction_Amount": 2450.00,
        "Transaction_Type": "Transfer",
        "Transaction_Location": "Mexico City, Mexico",
        "Transaction_Time": "2025-01-20 03:17:34",
        "Device_Used": "Mobile",
        "Account_Age": 3,
        "Credit_Score": 420,
        "Previous_Fraud": 1
    }
    tx_response = service.predict_transaction(sample_transaction)
    import json
    print(json.dumps(tx_response, indent=2))

    # 2. Test NLP Phishing Text Scam API
    print("\n--- [DEMO 2: POST /predict_text - SMS / Email Phishing Scam API] ---")
    sample_sms = "URGENT: Your Chase Bank account has been suspended due to unauthorized login. Click http://chase-verify-security.com to restore access immediately."
    sms_response = service.predict_text_scam(sample_sms)
    print(json.dumps(sms_response, indent=2))
