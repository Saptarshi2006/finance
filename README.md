# Fraud Detection ML Model Training & Explainability Pipeline

Production-ready machine learning framework for training XGBoost / LightGBM fraud detection models on tabular financial transaction data, complete with SHAP explainability and joblib artifact packaging for FastAPI model serving.

---

## 📁 Repository Structure

```
Fraud Detection ML training/
├── data/
│   ├── raw/                   # Drop your Kaggle CSV files here (creditcard.csv or banking_fraud.csv)
│   └── processed/             # Preprocessed & split dataset caches
├── models/                    # Saved artifacts (.joblib, .json schema, evaluation plots)
├── src/
│   ├── data_loader.py         # CSV loading & synthetic dataset generator
│   ├── preprocess.py          # Robust scaling, categorical encoding & class imbalance calculation
│   ├── train.py               # XGBoost & LightGBM training engine
│   ├── evaluate.py            # PR-AUC, ROC-AUC, Precision/Recall & Confusion Matrix plots
│   ├── explainability.py      # Fast SHAP TreeExplainer for per-transaction XAI
│   └── export.py              # Packaging model + preprocessor into joblib
├── main_train.py              # Main training execution script
├── serve_demo.py              # FastAPI reference implementation script
└── requirements.txt           # Python dependencies
```

---

## ⚡ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Add Kaggle Datasets
Place your Kaggle CSV file(s) inside the `data/raw/` directory:
- `data/raw/ai_banking_fraud_2025.csv` OR
- `data/raw/creditcard.csv`

*(Note: If no CSV file is placed in `data/raw/`, the training script will automatically generate a realistic synthetic benchmark dataset of 10,000 transactions to validate the pipeline).*

### 3. Run Training Pipeline
```bash
python main_train.py
```
This will:
- Train an XGBoost classifier tuned with `scale_pos_weight` and `aucpr` loss.
- Output metrics (PR-AUC, ROC-AUC, Precision, Recall, Confusion Matrix).
- Save `models/plots/confusion_matrix.png` and `models/plots/pr_curve.png`.
- Export `models/fraud_model_pipeline.joblib` and `models/feature_metadata.json`.

---

## 🔌 Hand-off to FastAPI Backend Teammate

Your backend teammate can directly copy `models/fraud_model_pipeline.joblib` into their FastAPI project.

To test how FastAPI will serve predictions and SHAP explainability in **< 10ms**, run:
```bash
python serve_demo.py
```

### Sample API Output:
```json
{
  "fraud_probability": 0.8942,
  "is_fraud": true,
  "risk_level": "HIGH",
  "top_risk_factors": [
    {
      "feature": "Risk_Score",
      "impact_score": 0.3842,
      "risk_direction": "Increases Fraud Risk"
    },
    {
      "feature": "Transaction_Amount",
      "impact_score": 0.2105,
      "risk_direction": "Increases Fraud Risk"
    },
    {
      "feature": "Account_Age_Months",
      "impact_score": 0.1544,
      "risk_direction": "Increases Fraud Risk"
    }
  ]
}
```
