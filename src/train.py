import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression

class ModelTrainer:
    """
    Model Trainer module supporting tuned tabular models for Fraud Detection.
    """

    def __init__(self, model_type: str = "xgboost"):
        self.model_type = model_type.lower()
        self.model = None

    def train(self, X_train, y_train, X_val=None, y_val=None, scale_pos_weight: float = 1.0, random_state: int = 42):
        """Trains chosen model on training data."""
        print(f"\n[ModelTrainer] Training tuned '{self.model_type}' model (scale_pos_weight={scale_pos_weight:.2f})...")

        if self.model_type == "xgboost":
            self.model = xgb.XGBClassifier(
                n_estimators=500,
                max_depth=5,
                learning_rate=0.03,
                subsample=0.85,
                colsample_bytree=0.85,
                gamma=1.0,
                min_child_weight=3,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                random_state=random_state,
                n_jobs=-1
            )
            eval_set = [(X_train, y_train)]
            if X_val is not None and y_val is not None:
                eval_set.append((X_val, y_val))
            
            self.model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=100
            )

        elif self.model_type == "lightgbm":
            self.model = lgb.LGBMClassifier(
                n_estimators=500,
                max_depth=6,
                num_leaves=31,
                learning_rate=0.03,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=scale_pos_weight,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1
            )
            self.model.fit(X_train, y_train)

        elif self.model_type == "ensemble":
            xgb_clf = xgb.XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.03,
                scale_pos_weight=scale_pos_weight, random_state=random_state, n_jobs=-1
            )
            lgb_clf = lgb.LGBMClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.03,
                scale_pos_weight=scale_pos_weight, random_state=random_state, n_jobs=-1, verbose=-1
            )
            self.model = VotingClassifier(
                estimators=[('xgb', xgb_clf), ('lgb', lgb_clf)],
                voting='soft'
            )
            self.model.fit(X_train, y_train)

        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

        print(f"[ModelTrainer] Successfully trained {self.model_type} model.")
        return self.model

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
