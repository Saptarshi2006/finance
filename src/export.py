import os
import json
import joblib

class ArtifactExporter:
    """
    Exports trained ML models, preprocessors, feature metadata, and SHAP explainers 
    into clean production artifacts for backend serving.
    """

    def __init__(self, export_dir: str = "models"):
        self.export_dir = export_dir
        os.makedirs(self.export_dir, exist_ok=True)

    def export_pipeline(self, model, preprocessor, feature_names: list, metadata: dict = None, filename: str = "fraud_model_pipeline.joblib"):
        """Saves combined pipeline artifact containing model, preprocessor, and feature schema."""
        artifact_path = os.path.join(self.export_dir, filename)
        
        artifact_payload = {
            "model": model,
            "preprocessor": preprocessor,
            "feature_names": feature_names,
            "metadata": metadata or {}
        }
        
        joblib.dump(artifact_payload, artifact_path)
        print(f"\n[ArtifactExporter] Exported production pipeline to: {artifact_path}")
        return artifact_path

    def export_feature_metadata(self, numeric_cols: list, categorical_cols: list = None, target_col: str = "Is_Fraud", filename: str = "feature_metadata.json"):
        """Saves feature schema documentation for backend developer API validation."""
        meta_path = os.path.join(self.export_dir, filename)
        
        numeric_cols = numeric_cols or []
        categorical_cols = categorical_cols or []

        schema = {
            "target_column": target_col,
            "numerical_features": numeric_cols,
            "categorical_features": categorical_cols,
            "expected_input_format": {
                col: "float/int" for col in numeric_cols
            }
        }
        for col in categorical_cols:
            schema["expected_input_format"][col] = "string (e.g., 'Online', 'ATM')"

        with open(meta_path, "w") as f:
            json.dump(schema, f, indent=2)
            
        print(f"[ArtifactExporter] Saved feature schema JSON to: {meta_path}")
        return meta_path
