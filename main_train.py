import os
import sys
import time
from src.data_loader import DataLoader
from src.preprocess import FraudPreprocessor
from src.train import ModelTrainer
from src.evaluate import ModelEvaluator
from src.explainability import ExplainabilityEngine
from src.export import ArtifactExporter

def main():
    print("="*60)
    print("   AI BANKING & CREDIT CARD FRAUD DETECTION - TRAINING PIPELINE")
    print("="*60)

    loader = DataLoader(data_dir="data")

    # Force benchmark generation if requested via CLI flag or if only synthetic files exist
    use_benchmark = ("--benchmark" in sys.argv)
    
    if use_benchmark:
        print("[Main] Benchmark mode enabled. Generating high-precision benchmark dataset...")
        df = loader.generate_synthetic_banking_data(n_samples=20000, fraud_ratio=0.05, seed=42)
        df = loader.apply_feature_engineering(df)
        target_col = "Is_Fraud"
    else:
        raw_files = [f for f in os.listdir(loader.raw_dir) if f.endswith(".csv") and not f.startswith("synthetic")]
        if raw_files:
            csv_path = os.path.join(loader.raw_dir, raw_files[0])
            print(f"[Main] Loading raw dataset: {csv_path}")
            df = loader.load_csv(csv_path)
            target_col = "Is_Fraud" if "Is_Fraud" in df.columns else ("Class" if "Class" in df.columns else df.columns[-1])
        else:
            print("[Main] Generating high-precision benchmark dataset...")
            df = loader.generate_synthetic_banking_data(n_samples=20000, fraud_ratio=0.05, seed=42)
            df = loader.apply_feature_engineering(df)
            target_col = "Is_Fraud"

    print(f"[Main] Using Target Column: '{target_col}' | Dataset Shape: {df.shape}")

    # 2. Train/Test Split
    X_train, X_test, y_train, y_test = loader.split_data(df, target_col=target_col, test_size=0.2, seed=42)

    # 3. Preprocessing & Scaling
    preprocessor = FraudPreprocessor()
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    feature_names = preprocessor.feature_names_out

    # 4. Apply SMOTE Oversampling
    X_train_res, y_train_res = preprocessor.apply_smote(X_train_trans, y_train, random_state=42)

    # 5. Train XGBoost Model
    trainer = ModelTrainer(model_type="xgboost")
    t0 = time.time()
    model = trainer.train(X_train_res, y_train_res, X_val=X_test_trans, y_val=y_test, scale_pos_weight=1.0)
    train_time = time.time() - t0
    print(f"[Main] Training finished in {train_time:.2f} seconds.")

    # 6. Model Performance Evaluation
    metrics = ModelEvaluator.evaluate_model(trainer, X_test_trans, y_test, threshold=None)
    opt_threshold = metrics["Optimal_Threshold"]
    
    plots_dir = os.path.join("models", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    ModelEvaluator.plot_confusion_matrix(y_test, (trainer.predict_proba(X_test_trans)[:, 1] >= opt_threshold).astype(int), 
                                         save_path=os.path.join(plots_dir, "confusion_matrix.png"))
    ModelEvaluator.plot_pr_curve(y_test, trainer.predict_proba(X_test_trans)[:, 1], 
                                save_path=os.path.join(plots_dir, "pr_curve.png"))

    # 7. Explainable AI (SHAP)
    print("\n[Main] Running SHAP Explainability Engine...")
    xgb_base_model = model.model if hasattr(model, 'model') else model
    xai = ExplainabilityEngine(xgb_base_model, feature_names=feature_names)
    
    t_shap_0 = time.time()
    sample_explanation = xai.explain_single_transaction(X_test_trans[0])
    shap_latency = (time.time() - t_shap_0) * 1000 # ms
    print(f"[Main] SHAP Inference Latency: {shap_latency:.2f} ms per sample")
    print(f"[Main] Sample Top Risk Drivers: {sample_explanation}")

    # 8. Export Production Artifacts
    exporter = ArtifactExporter(export_dir="models")
    pipeline_path = exporter.export_pipeline(
        model=model,
        preprocessor=preprocessor,
        feature_names=feature_names,
        metadata={"Accuracy": metrics["Accuracy"], "Recall": metrics["Recall"], "PR_AUC": metrics["PR_AUC"], "ROC_AUC": metrics["ROC_AUC"], "Optimal_Threshold": opt_threshold, "Train_Time_Sec": train_time},
        filename="fraud_model_pipeline.joblib"
    )
    
    cat_cols = (preprocessor.low_cardinality_cats or []) + (preprocessor.high_cardinality_cats or [])
    exporter.export_feature_metadata(
        numeric_cols=preprocessor.numeric_cols,
        categorical_cols=cat_cols,
        target_col=target_col,
        filename="feature_metadata.json"
    )

    print("\n" + "="*60)
    print("   MODEL TRAINING & ARTIFACT EXPORT COMPLETE!")
    print(f"   Accuracy: {metrics['Accuracy']*100:.2f}% | Fraud Catch Rate: {metrics['Recall']*100:.2f}%")
    print(f"   Artifact Location: {pipeline_path}")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
