import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

class FraudPreprocessor:
    """
    Advanced preprocessing pipeline for tabular Fraud Detection data.
    Scales numerical features with RobustScaler, frequency-encodes high cardinality categorical features,
    one-hot encodes low cardinality features, and optionally applies SMOTE oversampling.
    """

    def __init__(self, numeric_cols: list = None, categorical_cols: list = None, max_onehot_cardinality: int = 10):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.max_onehot_cardinality = max_onehot_cardinality
        self.low_cardinality_cats = []
        self.high_cardinality_cats = []
        self.freq_maps = {}
        self.pipeline = None
        self.feature_names_out = None

    def fit_transform(self, X: pd.DataFrame, y: pd.Series = None) -> np.ndarray:
        """Fits preprocessor transformers on training data and transforms X."""
        X_df = X.copy()
        self._infer_column_types(X_df)

        for col in self.high_cardinality_cats:
            freq = X_df[col].value_counts(normalize=True).to_dict()
            self.freq_maps[col] = freq
            freq_col_name = f"{col}_Freq"
            X_df[freq_col_name] = X_df[col].map(freq).fillna(0.0)
            if freq_col_name not in self.numeric_cols:
                self.numeric_cols.append(freq_col_name)

        X_df = X_df.drop(columns=self.high_cardinality_cats, errors='ignore')

        self._build_pipeline()
        X_trans = self.pipeline.fit_transform(X_df)
        self.feature_names_out = self._get_feature_names()
        return X_trans

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transforms unseen test data using fitted transformers."""
        if self.pipeline is None:
            raise RuntimeError("FraudPreprocessor must be fitted before calling transform().")
        
        X_df = X.copy()
        for col in self.high_cardinality_cats:
            freq = self.freq_maps.get(col, {})
            freq_col_name = f"{col}_Freq"
            X_df[freq_col_name] = X_df[col].map(freq).fillna(0.0)

        X_df = X_df.drop(columns=self.high_cardinality_cats, errors='ignore')
        return self.pipeline.transform(X_df)

    def apply_smote(self, X_train_trans: np.ndarray, y_train: pd.Series, random_state: int = 42):
        """Applies SMOTE oversampling to balance minority fraud class."""
        print(f"[Preprocessor] Applying SMOTE oversampling... Pre-SMOTE class counts: {np.bincount(y_train)}")
        smote = SMOTE(random_state=random_state)
        X_res, y_res = smote.fit_resample(X_train_trans, y_train)
        print(f"[Preprocessor] Post-SMOTE class counts: {np.bincount(y_res)}")
        return X_res, y_res

    def _infer_column_types(self, X: pd.DataFrame):
        if self.numeric_cols is None:
            self.numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

        if self.categorical_cols is None:
            raw_cats = X.select_dtypes(include=["object", "category"]).columns.tolist()
            self.low_cardinality_cats = [c for c in raw_cats if X[c].nunique() <= self.max_onehot_cardinality]
            self.high_cardinality_cats = [c for c in raw_cats if X[c].nunique() > self.max_onehot_cardinality]
        else:
            self.low_cardinality_cats = [c for c in self.categorical_cols if X[c].nunique() <= self.max_onehot_cardinality]
            self.high_cardinality_cats = [c for c in self.categorical_cols if X[c].nunique() > self.max_onehot_cardinality]

    def _build_pipeline(self):
        transformers = []

        if self.numeric_cols:
            num_transformer = Pipeline(steps=[
                ('scaler', RobustScaler())
            ])
            transformers.append(('num', num_transformer, self.numeric_cols))

        if self.low_cardinality_cats:
            cat_transformer = Pipeline(steps=[
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])
            transformers.append(('cat', cat_transformer, self.low_cardinality_cats))

        self.pipeline = ColumnTransformer(transformers=transformers, remainder='drop')

    def _get_feature_names(self) -> list:
        feature_names = []
        if self.numeric_cols:
            feature_names.extend(self.numeric_cols)

        if self.low_cardinality_cats and hasattr(self.pipeline, 'named_transformers_'):
            cat_encoder = self.pipeline.named_transformers_['cat'].named_steps['onehot']
            cat_features = cat_encoder.get_feature_names_out(self.low_cardinality_cats).tolist()
            feature_names.extend(cat_features)

        return feature_names

    @staticmethod
    def compute_scale_pos_weight(y: pd.Series) -> float:
        n_neg = (y == 0).sum()
        n_pos = (y == 1).sum()
        if n_pos == 0:
            return 1.0
        return n_neg / n_pos
