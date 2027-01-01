from __future__ import annotations

import copy
import io
import os
import pickle
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.datasets import load_diabetes, load_iris, load_wine
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def _to_native(val: Any) -> Any:
    """Convert numpy/pandas scalars and non-finite floats into JSON-safe Python types."""
    if val is None:
        return None
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        if not np.isfinite(val):
            return None
        return float(val)
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        return str(val)
    if pd.isna(val):
        return None
    return val


def _df_to_records(df: Optional[pd.DataFrame], limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    subset = df.head(limit) if limit is not None else df
    records = subset.to_dict(orient="records")
    return [{str(k): _to_native(v) for k, v in row.items()} for row in records]


class MLPipeline:
    """Stateful end-to-end AutoML pipeline: Upload -> EDA -> Preprocess -> Train -> Finetune -> Predict."""

    def __init__(self) -> None:
        self.reset_all()

    def reset_all(self) -> None:
        self.filename: Optional[str] = None
        self.raw_df: Optional[pd.DataFrame] = None
        self.df: Optional[pd.DataFrame] = None
        self.fitted_steps: List[Dict[str, Any]] = []
        self.preprocess_history: List[Dict[str, Any]] = []

        self.problem: Optional[str] = None
        self.algorithm: Optional[str] = None
        self.target_column: Optional[str] = None
        self.split_value: float = 80.0
        self.feature_columns: List[str] = []

        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None

        self.baseline_model: Any = None
        self.baseline_metrics: Dict[str, Any] = {}
        self.baseline_score: float = 0.0

        self.random_model: Any = None
        self.random_metrics: Dict[str, Any] = {}
        self.random_score: Optional[float] = None
        self.random_best_params: Dict[str, Any] = {}

        self.grid_model: Any = None
        self.grid_metrics: Dict[str, Any] = {}
        self.grid_score: Optional[float] = None
        self.grid_best_params: Dict[str, Any] = {}

        self.selected_variant: str = "original"
        self.active_model: Any = None
        self.active_metrics: Dict[str, Any] = {}

    def _clear_training_state(self) -> None:
        self.problem = None
        self.algorithm = None
        self.target_column = None
        self.feature_columns = []
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.baseline_model = None
        self.baseline_metrics = {}
        self.baseline_score = 0.0
        self.random_model = None
        self.random_metrics = {}
        self.random_score = None
        self.random_best_params = {}
        self.grid_model = None
        self.grid_metrics = {}
        self.grid_score = None
        self.grid_best_params = {}
        self.selected_variant = "original"
        self.active_model = None
        self.active_metrics = {}

    def get_status(self) -> Dict[str, Any]:
        has_data = self.df is not None and not self.df.empty
        null_count = int(self.df.isna().sum().sum()) if has_data else 0
        non_numeric_count = (
            int(sum(1 for col in self.df.columns if not is_numeric_dtype(self.df[col])))
            if has_data
            else 0
        )
        return {
            "dataset_loaded": has_data,
            "filename": self.filename,
            "rows": int(self.df.shape[0]) if has_data else 0,
            "cols": int(self.df.shape[1]) if has_data else 0,
            "preprocess_steps": len(self.preprocess_history),
            "null_count": null_count,
            "non_numeric_count": non_numeric_count,
            "ready_for_training": has_data and null_count == 0 and non_numeric_count == 0,
            "model_trained": self.baseline_model is not None,
            "model_finetuned": self.random_model is not None or self.grid_model is not None,
            "selected_variant": self.selected_variant if self.active_model is not None else None,
            "problem": self.problem,
            "algorithm": self.algorithm,
            "target_column": self.target_column,
        }

    # ------------------------------------------------------------------
    # Stage 1: Data Ingestion
    # ------------------------------------------------------------------
    def _decode_csv(self, contents: bytes) -> pd.DataFrame:
        last_err: Optional[Exception] = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                text = contents.decode(encoding)
                return pd.read_csv(io.StringIO(text))
            except Exception as exc:
                last_err = exc
        raise ValueError(f"Could not decode CSV file: {last_err}")

    def load_csv_bytes(self, contents: bytes, filename: str) -> Dict[str, Any]:
        df = self._decode_csv(contents)
        if df.empty or len(df.columns) == 0:
            raise ValueError("Uploaded CSV contains no rows or columns.")
        self.reset_all()
        self.filename = filename
        self.raw_df = df.copy()
        self.df = df.copy()
        return {"status": 1, "filename": filename, "summary": self.get_dimension()}

    def load_sample_dataset(self, name: str = "iris") -> Dict[str, Any]:
        self.reset_all()
        if name == "iris":
            ds = load_iris(as_frame=True)
            df = ds.frame.copy()
            species_map = {i: str(label) for i, label in enumerate(ds.target_names)}
            df["species"] = df["target"].map(species_map)
            df = df.drop(columns=["target"])
            filename = "iris_sample.csv"
        elif name == "wine":
            ds = load_wine(as_frame=True)
            df = ds.frame.copy()
            filename = "wine_sample.csv"
        elif name == "diabetes":
            ds = load_diabetes(as_frame=True)
            df = ds.frame.copy()
            filename = "diabetes_regression_sample.csv"
        elif name == "my_data":
            candidate = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "frontend", "my_data.csv")
            )
            if os.path.exists(candidate):
                df = pd.read_csv(candidate)
                filename = "my_data.csv"
            else:
                raise FileNotFoundError("my_data.csv not found in frontend directory.")
        else:
            raise ValueError(f"Unknown sample dataset '{name}'.")

        self.filename = filename
        self.raw_df = df.copy()
        self.df = df.copy()
        return {"status": 1, "filename": filename, "summary": self.get_dimension()}

    def get_dimension(self) -> Dict[str, Any]:
        if self.df is None:
            return {"rows": 0, "cols": 0, "des": {}, "missing": {}}
        rows, cols = self.df.shape
        des = {str(col): str(dtype) for col, dtype in self.df.dtypes.items()}
        missing = {str(col): int(self.df[col].isna().sum()) for col in self.df.columns}
        return {"rows": int(rows), "cols": int(cols), "des": des, "missing": missing}

    def get_data(self, limit: Optional[int] = 200) -> List[Dict[str, Any]]:
        return _df_to_records(self.df, limit=limit)

    # ------------------------------------------------------------------
    # Stage 2: Exploratory Data Analysis
    # ------------------------------------------------------------------
    def get_analysis_data(self) -> List[Dict[str, Any]]:
        return _df_to_records(self.df, limit=500)

    def get_analysis_summary(self) -> Dict[str, Any]:
        if self.df is None or self.df.empty:
            raise ValueError("No dataset loaded. Please upload a CSV file first.")

        df = self.df
        numeric_cols = [str(c) for c in df.columns if is_numeric_dtype(df[c])]
        categorical_cols = [str(c) for c in df.columns if not is_numeric_dtype(df[c])]

        overview = {
            "filename": self.filename,
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "duplicates": int(df.duplicated().sum()),
            "total_missing": int(df.isna().sum().sum()),
            "numeric_count": len(numeric_cols),
            "categorical_count": len(categorical_cols),
            "memory_kb": round(float(df.memory_usage(deep=True).sum()) / 1024.0, 2),
        }

        columns_profile: List[Dict[str, Any]] = []
        for col in df.columns:
            series = df[col]
            missing = int(series.isna().sum())
            non_null = int(series.notna().sum())
            missing_pct = round((missing / len(df)) * 100.0, 2) if len(df) else 0.0
            unique_count = int(series.nunique(dropna=True))

            profile: Dict[str, Any] = {
                "name": str(col),
                "dtype": str(series.dtype),
                "kind": "numeric" if is_numeric_dtype(series) else "categorical",
                "non_null": non_null,
                "missing": missing,
                "missing_pct": missing_pct,
                "unique_count": unique_count,
            }

            if is_numeric_dtype(series):
                clean = series.dropna().astype(float)
                if len(clean) > 0:
                    profile.update(
                        {
                            "mean": _to_native(round(float(clean.mean()), 4)),
                            "std": _to_native(round(float(clean.std()), 4)) if len(clean) > 1 else 0.0,
                            "min": _to_native(round(float(clean.min()), 4)),
                            "q25": _to_native(round(float(clean.quantile(0.25)), 4)),
                            "median": _to_native(round(float(clean.median()), 4)),
                            "q75": _to_native(round(float(clean.quantile(0.75)), 4)),
                            "max": _to_native(round(float(clean.max()), 4)),
                            "skew": _to_native(round(float(clean.skew()), 4)) if len(clean) > 2 else 0.0,
                        }
                    )
                    counts, bin_edges = np.histogram(clean.values, bins=min(10, max(1, unique_count)))
                    bins = [f"{round(float(bin_edges[i]), 2)}–{round(float(bin_edges[i+1]), 2)}" for i in range(len(counts))]
                    profile["histogram"] = {"bins": bins, "counts": [int(c) for c in counts]}
                else:
                    profile["histogram"] = {"bins": [], "counts": []}
            else:
                vc = series.dropna().astype(str).value_counts().head(10)
                profile["top_values"] = [
                    {"label": str(idx), "count": int(cnt)} for idx, cnt in vc.items()
                ]

            columns_profile.append(profile)

        correlation = {"columns": [], "matrix": []}
        if len(numeric_cols) >= 2:
            corr_cols = numeric_cols[:15]
            corr_df = df[corr_cols].corr().fillna(0.0)
            correlation = {
                "columns": corr_cols,
                "matrix": [[round(float(v), 3) for v in row] for row in corr_df.values],
            }

        return {
            "overview": overview,
            "columns": columns_profile,
            "correlation": correlation,
        }

    # ------------------------------------------------------------------
    # Stage 3: Preprocessing
    # ------------------------------------------------------------------
    def get_preprocess_data(self) -> List[Dict[str, Any]]:
        return _df_to_records(self.df, limit=300)

    def get_null_str(self) -> Dict[str, Any]:
        if self.df is None:
            return {"null": 0, "str": 0, "null_columns": [], "non_numeric_columns": []}
        null_cols = [str(c) for c in self.df.columns if self.df[c].isna().any()]
        non_num_cols = [str(c) for c in self.df.columns if not is_numeric_dtype(self.df[c])]
        return {
            "null": int(self.df.isna().sum().sum()),
            "str": len(non_num_cols),
            "null_columns": null_cols,
            "non_numeric_columns": non_num_cols,
        }

    def get_describe(self) -> Dict[str, Dict[str, Any]]:
        if self.df is None or self.df.empty:
            return {}
        result: Dict[str, Dict[str, Any]] = {}
        for col in self.df.columns:
            desc = self.df[col].describe()
            result[str(col)] = {
                str(k): _to_native(round(float(v), 4)) if isinstance(v, (int, float, np.number)) else _to_native(v)
                for k, v in desc.items()
            }
            result[str(col)]["dtype"] = str(self.df[col].dtype)
            result[str(col)]["nulls"] = int(self.df[col].isna().sum())
        return result

    def get_unique(self) -> Dict[str, List[Any]]:
        if self.df is None or self.df.empty:
            return {}
        result: Dict[str, List[Any]] = {}
        for col in self.df.columns:
            vals = self.df[col].dropna().unique()[:20]
            result[str(col)] = [_to_native(v) for v in vals]
        return result

    def get_preprocess_history(self) -> List[Dict[str, Any]]:
        return list(self.preprocess_history)

    def reset_preprocess(self) -> Dict[str, Any]:
        if self.raw_df is None:
            raise ValueError("No dataset loaded.")
        self.df = self.raw_df.copy()
        self.fitted_steps = []
        self.preprocess_history = []
        self._clear_training_state()
        return {"status": 1, "message": "Dataset reset to original upload.", "summary": self.get_dimension()}

    def apply_preprocess(self, col_input: Any, operation: str) -> Dict[str, Any]:
        if self.df is None or self.df.empty:
            raise ValueError("No dataset loaded.")

        if isinstance(col_input, dict):
            selected_cols = [str(k) for k, v in col_input.items() if bool(v) and k in self.df.columns]
        elif isinstance(col_input, list):
            selected_cols = [str(k) for k in col_input if k in self.df.columns]
        else:
            selected_cols = []

        op = operation.strip().lower()
        row_only_ops = {"drop_duplicates"}
        if op not in row_only_ops and not selected_cols:
            raise ValueError("Please select at least one column.")

        df = self.df.copy()
        step_record: Dict[str, Any] = {"operation": op, "columns": selected_cols}

        if op in ("fillna", "fillna_mean"):
            fill_values: Dict[str, Any] = {}
            for col in selected_cols:
                if is_numeric_dtype(df[col]):
                    val = round(float(df[col].mean()), 4) if df[col].notna().any() else 0.0
                else:
                    mode_vals = df[col].mode(dropna=True)
                    val = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "Unknown"
                df[col] = df[col].fillna(val)
                fill_values[col] = val
            step_record["fill_values"] = fill_values

        elif op == "fillna_median":
            fill_values = {}
            for col in selected_cols:
                if is_numeric_dtype(df[col]):
                    val = round(float(df[col].median()), 4) if df[col].notna().any() else 0.0
                else:
                    mode_vals = df[col].mode(dropna=True)
                    val = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "Unknown"
                df[col] = df[col].fillna(val)
                fill_values[col] = val
            step_record["fill_values"] = fill_values

        elif op == "fillna_mode":
            fill_values = {}
            for col in selected_cols:
                mode_vals = df[col].mode(dropna=True)
                val = _to_native(mode_vals.iloc[0]) if len(mode_vals) > 0 else (0.0 if is_numeric_dtype(df[col]) else "Unknown")
                df[col] = df[col].fillna(val)
                fill_values[col] = val
            step_record["fill_values"] = fill_values

        elif op == "dropna":
            before = len(df)
            df = df.dropna(subset=selected_cols).reset_index(drop=True)
            step_record["rows_removed"] = before - len(df)

        elif op == "drop_duplicates":
            before = len(df)
            subset = selected_cols if selected_cols else None
            df = df.drop_duplicates(subset=subset).reset_index(drop=True)
            step_record["rows_removed"] = before - len(df)

        elif op in ("lableencode", "labelencode"):
            encoders: Dict[str, LabelEncoder] = {}
            for col in selected_cols:
                if df[col].isna().any():
                    raise ValueError(f"Column '{col}' contains null values. Fill or drop nulls before Label Encoding.")
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                encoders[col] = le
            step_record["operation"] = "labelencode"
            step_record["encoders"] = encoders

        elif op == "onehotencode":
            for col in selected_cols:
                if df[col].isna().any():
                    raise ValueError(f"Column '{col}' contains null values. Fill or drop nulls before One-Hot Encoding.")
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            encoded = encoder.fit_transform(df[selected_cols].astype(str))
            encoded_cols = [str(c) for c in encoder.get_feature_names_out(selected_cols)]
            encoded_df = pd.DataFrame(encoded, columns=encoded_cols, index=df.index)
            df = pd.concat([df.drop(columns=selected_cols), encoded_df], axis=1)
            step_record["encoder"] = encoder
            step_record["encoded_columns"] = encoded_cols

        elif op == "standard_scale":
            for col in selected_cols:
                if not is_numeric_dtype(df[col]):
                    raise ValueError(f"Column '{col}' must be numeric for Standard Scaling.")
                if df[col].isna().any():
                    raise ValueError(f"Column '{col}' contains null values. Fill or drop nulls before scaling.")
            scaler = StandardScaler()
            df[selected_cols] = scaler.fit_transform(df[selected_cols].astype(float))
            step_record["scaler"] = scaler

        elif op == "minmax_scale":
            for col in selected_cols:
                if not is_numeric_dtype(df[col]):
                    raise ValueError(f"Column '{col}' must be numeric for MinMax Scaling.")
                if df[col].isna().any():
                    raise ValueError(f"Column '{col}' contains null values. Fill or drop nulls before scaling.")
            scaler = MinMaxScaler()
            df[selected_cols] = scaler.fit_transform(df[selected_cols].astype(float))
            step_record["scaler"] = scaler

        elif op == "reduction":
            if len(df.columns) - len(selected_cols) < 2:
                raise ValueError("Cannot drop so many columns that fewer than 2 columns remain.")
            df = df.drop(columns=selected_cols)

        elif op == "to_numeric":
            for col in selected_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        elif op == "to_string":
            for col in selected_cols:
                df[col] = df[col].astype(str)

        else:
            raise ValueError(f"Unsupported preprocessing operation: '{operation}'")

        self.df = df
        self.fitted_steps.append(step_record)
        self.preprocess_history.append(
            {
                "step": len(self.preprocess_history) + 1,
                "operation": step_record["operation"],
                "columns": selected_cols,
                "resulting_shape": [int(df.shape[0]), int(df.shape[1])],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        # Preprocessing invalidated previously trained models
        self._clear_training_state()
        return {
            "status": 1,
            "message": f"Applied {step_record['operation']} on {len(selected_cols) or 'all'} column(s).",
            "summary": self.get_dimension(),
            "null_str": self.get_null_str(),
            "history": self.preprocess_history,
        }

    # ------------------------------------------------------------------
    # Stage 4: Model Training
    # ------------------------------------------------------------------
    def get_columns(self) -> List[str]:
        if self.df is None:
            return []
        return [str(c) for c in self.df.columns]

    def _build_estimator(self, problem: str, algorithm: str) -> Any:
        prob = problem.strip()
        algo = algorithm.strip().lower()

        if prob == "Regression":
            mapping = {
                "linear": lambda: LinearRegression(),
                "polynomial": lambda: Pipeline(
                    [("poly", PolynomialFeatures(degree=2, include_bias=False)), ("model", LinearRegression())]
                ),
                "ridge": lambda: Ridge(alpha=1.0),
                "lasso": lambda: Lasso(alpha=0.1, max_iter=5000),
                "decisiontree": lambda: DecisionTreeRegressor(max_depth=5, random_state=42),
                "randomforest": lambda: RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
                "gradientboosting": lambda: GradientBoostingRegressor(random_state=42),
                "svr": lambda: Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", C=10.0, epsilon=0.1))]),
            }
        elif prob == "Classification":
            mapping = {
                "logistic": lambda: Pipeline(
                    [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=42))]
                ),
                "knn": lambda: Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=5))]),
                "svc": lambda: Pipeline(
                    [("scaler", StandardScaler()), ("model", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42))]
                ),
                "decisiontree": lambda: DecisionTreeClassifier(criterion="gini", max_depth=5, random_state=42),
                "randomforest": lambda: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
                "gradientboosting": lambda: GradientBoostingClassifier(random_state=42),
                "naivebayes": lambda: GaussianNB(),
            }
        else:
            raise ValueError(f"Unsupported problem type '{problem}'. Choose Regression or Classification.")

        if algo not in mapping:
            raise ValueError(f"Unsupported algorithm '{algorithm}' for {problem}.")
        return mapping[algo]()

    def _extract_feature_importance(self, model: Any, feature_names: List[str]) -> List[Dict[str, Any]]:
        est = model.steps[-1][1] if isinstance(model, Pipeline) else model
        importances = None
        if hasattr(est, "feature_importances_"):
            importances = np.asarray(est.feature_importances_, dtype=float)
        elif hasattr(est, "coef_"):
            coef = np.asarray(est.coef_, dtype=float)
            if coef.ndim > 1:
                importances = np.mean(np.abs(coef), axis=0)
            else:
                importances = np.abs(coef)

        if importances is None or len(importances) != len(feature_names):
            return []

        pairs = sorted(
            zip(feature_names, importances),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:12]
        return [{"feature": str(name), "importance": round(float(val), 4)} for name, val in pairs]

    def _compute_metrics(self, problem: str, model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Tuple[Dict[str, Any], float]:
        y_pred = model.predict(X_test)
        feature_imp = self._extract_feature_importance(model, list(X_test.columns))

        if problem == "Regression":
            r2 = float(r2_score(y_test, y_pred))
            mse = float(mean_squared_error(y_test, y_pred))
            rmse = float(np.sqrt(mse))
            mae = float(mean_absolute_error(y_test, y_pred))
            r2_pct = round(max(0.0, min(100.0, r2 * 100.0)), 2)

            sample_n = min(50, len(y_test))
            actual_vals = list(np.asarray(y_test, dtype=float)[:sample_n])
            pred_vals = list(np.asarray(y_pred, dtype=float)[:sample_n])
            actual_vs_pred = [
                {"index": i + 1, "actual": round(a, 4), "predicted": round(p, 4)}
                for i, (a, p) in enumerate(zip(actual_vals, pred_vals))
            ]

            metrics = {
                "R2score": round(r2, 4),
                "R2pct": r2_pct,
                "MSE": round(mse, 4),
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "actual_vs_pred": actual_vs_pred,
                "feature_importance": feature_imp,
                "primary_score": r2_pct,
            }
            return metrics, r2_pct

        acc = round(float(accuracy_score(y_test, y_pred)) * 100.0, 2)
        prec = round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)) * 100.0, 2)
        rec = round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)) * 100.0, 2)
        f1 = round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)) * 100.0, 2)

        labels = [str(lbl) for lbl in np.unique(np.concatenate([np.asarray(y_test), np.asarray(y_pred)]))]
        cm = confusion_matrix(y_test, y_pred).tolist()

        metrics = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1Score": f1,
            "confusion_matrix": {"labels": labels, "matrix": cm},
            "feature_importance": feature_imp,
            "primary_score": acc,
        }
        return metrics, acc

    def model_build(self, problem: str, algorithm: str, splitvalue: Any, target: str) -> Dict[str, Any]:
        if self.df is None or self.df.empty:
            return {"status": "negative", "metrics": None, "error": "No dataset loaded."}

        if target not in self.df.columns:
            return {"status": "negative", "metrics": None, "error": f"Target column '{target}' not found."}

        df = copy.deepcopy(self.df)
        if df.isna().sum().sum() > 0:
            return {
                "status": "negative",
                "metrics": None,
                "error": "Dataset still contains missing values. Please clean them in Preprocess first.",
            }

        y = df.pop(target)
        X = df

        if X.shape[1] == 0:
            return {"status": "negative", "metrics": None, "error": "At least one feature column is required."}

        non_numeric_features = [str(c) for c in X.columns if not is_numeric_dtype(X[c])]
        if non_numeric_features:
            return {
                "status": "negative",
                "metrics": None,
                "error": f"Non-numeric feature column(s) found: {', '.join(non_numeric_features)}. Please encode or drop them in Preprocess.",
            }

        if problem == "Regression" and not is_numeric_dtype(y):
            return {
                "status": "negative",
                "metrics": None,
                "error": f"Target column '{target}' must be numeric for Regression.",
            }

        try:
            train_pct = float(splitvalue)
        except (TypeError, ValueError):
            return {"status": "negative", "metrics": None, "error": f"Invalid train split percentage: {splitvalue}"}

        if not (10.0 <= train_pct <= 95.0):
            return {"status": "negative", "metrics": None, "error": "Train split percentage must be between 10 and 95."}

        test_size = round(1.0 - (train_pct / 100.0), 4)

        try:
            stratify_arg = None
            if problem == "Classification":
                counts = y.value_counts()
                if len(counts) >= 2 and int(counts.min()) >= 2 and int(len(y) * test_size) >= len(counts):
                    stratify_arg = y

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=stratify_arg
            )

            model = self._build_estimator(problem, algorithm)
            model.fit(X_train, y_train)
            metrics, score = self._compute_metrics(problem, model, X_test, y_test)

            self._clear_training_state()
            self.problem = problem
            self.algorithm = algorithm.strip().lower()
            self.target_column = target
            self.split_value = train_pct
            self.feature_columns = [str(c) for c in X.columns]

            self.X_train = X_train
            self.X_test = X_test
            self.y_train = y_train
            self.y_test = y_test

            self.baseline_model = model
            self.baseline_metrics = metrics
            self.baseline_score = score
            self.selected_variant = "original"
            self.active_model = model
            self.active_metrics = metrics

            response = dict(metrics)
            response["status"] = "positive"
            response["problem"] = problem
            response["algorithm"] = self.algorithm
            response["target"] = target
            response["train_rows"] = int(len(X_train))
            response["test_rows"] = int(len(X_test))
            return response
        except Exception as exc:
            return {"status": "negative", "metrics": None, "error": str(exc)}

    def get_pickle_bytes(self) -> bytes:
        if self.active_model is None:
            raise ValueError("No trained model available to export.")

        bundle = {
            "model": self.active_model,
            "variant": self.selected_variant,
            "problem": self.problem,
            "algorithm": self.algorithm,
            "target_column": self.target_column,
            "feature_columns": self.feature_columns,
            "fitted_steps": self.fitted_steps,
            "metrics": self.active_metrics,
        }
        return pickle.dumps(bundle)

    # ------------------------------------------------------------------
    # Stage 5: Hyperparameter Finetuning
    # ------------------------------------------------------------------
    def _param_grid_for(self, problem: str, algorithm: str) -> Dict[str, List[Any]]:
        algo = algorithm.lower()
        if problem == "Regression":
            grids = {
                "linear": {"fit_intercept": [True, False], "positive": [False, True]},
                "polynomial": {"poly__degree": [1, 2, 3], "model__fit_intercept": [True, False]},
                "ridge": {"alpha": [0.01, 0.1, 1.0, 10.0, 50.0], "fit_intercept": [True, False]},
                "lasso": {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0], "fit_intercept": [True, False]},
                "decisiontree": {
                    "max_depth": [2, 3, 5, 8, None],
                    "min_samples_split": [2, 5, 10],
                    "min_samples_leaf": [1, 2, 4],
                },
                "randomforest": {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [3, 6, 10, None],
                    "min_samples_split": [2, 5],
                },
                "gradientboosting": {
                    "n_estimators": [50, 100, 150],
                    "learning_rate": [0.03, 0.1, 0.2],
                    "max_depth": [2, 3, 5],
                },
                "svr": {
                    "svr__C": [0.5, 1.0, 10.0, 50.0],
                    "svr__epsilon": [0.01, 0.1, 0.5],
                    "svr__kernel": ["rbf", "linear"],
                },
            }
        else:
            grids = {
                "logistic": {
                    "model__C": [0.01, 0.1, 1.0, 10.0, 50.0],
                    "model__solver": ["lbfgs", "newton-cg"],
                },
                "knn": {
                    "model__n_neighbors": [3, 5, 7, 9, 11],
                    "model__weights": ["uniform", "distance"],
                    "model__p": [1, 2],
                },
                "svc": {
                    "model__C": [0.1, 1.0, 10.0, 50.0],
                    "model__gamma": ["scale", "auto"],
                    "model__kernel": ["rbf", "linear"],
                },
                "decisiontree": {
                    "criterion": ["gini", "entropy"],
                    "max_depth": [2, 4, 6, 10, None],
                    "min_samples_split": [2, 5, 10],
                },
                "randomforest": {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [3, 6, 10, None],
                    "min_samples_split": [2, 5],
                },
                "gradientboosting": {
                    "n_estimators": [50, 100, 150],
                    "learning_rate": [0.03, 0.1, 0.2],
                    "max_depth": [2, 3, 5],
                },
                "naivebayes": {"var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5, 1e-3]},
            }
        return grids.get(algo, {})

    def fetch_parameters(self) -> Dict[str, Any]:
        if self.baseline_model is None or self.algorithm is None or self.problem is None:
            raise ValueError("No trained model found. Please train a model first.")

        raw_params = self.baseline_model.get_params()
        clean_params = {
            str(k): _to_native(v) if isinstance(v, (int, float, bool, str, np.number, np.bool_)) or v is None else str(v)
            for k, v in raw_params.items()
            if not k.startswith("steps") and k not in ("memory", "verbose")
        }

        return {
            "algorithem": self.algorithm,
            "problem": self.problem,
            "target": self.target_column,
            "param": clean_params,
            "search_space": {k: [_to_native(x) for x in vals] for k, vals in self._param_grid_for(self.problem, self.algorithm).items()},
            "result": self.baseline_score,
            "baseline_metrics": self.baseline_metrics,
            "selected_variant": self.selected_variant,
            "finetuned": self.random_model is not None or self.grid_model is not None,
            "random_score": self.random_score,
            "grid_score": self.grid_score,
            "random_best_params": self.random_best_params,
            "grid_best_params": self.grid_best_params,
        }

    def finetune_model(self) -> Dict[str, Any]:
        if self.baseline_model is None or self.X_train is None or self.y_train is None:
            raise ValueError("Train a baseline model before running hyperparameter tuning.")

        param_grid = self._param_grid_for(self.problem, self.algorithm)
        if not param_grid:
            raise ValueError(f"No tuning grid configured for {self.algorithm}.")

        scoring = "r2" if self.problem == "Regression" else "accuracy"

        if self.problem == "Classification":
            min_class = int(pd.Series(self.y_train).value_counts().min())
            n_splits = max(2, min(5, min_class))
            cv: Any = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42) if min_class >= 2 else KFold(n_splits=2, shuffle=True, random_state=42)
        else:
            n_splits = max(2, min(5, len(self.y_train) // 3))
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        # Keep KNN n_neighbors <= smallest training fold size
        if self.algorithm == "knn" and "model__n_neighbors" in param_grid:
            max_k = max(1, int(len(self.X_train) * (n_splits - 1) / n_splits))
            valid_k = [k for k in param_grid["model__n_neighbors"] if k <= max_k]
            param_grid["model__n_neighbors"] = valid_k or [1]

        total_combos = 1
        for vals in param_grid.values():
            total_combos *= len(vals)

        rand_est = self._build_estimator(self.problem, self.algorithm)
        n_iter = min(10, total_combos)
        rand_search = RandomizedSearchCV(
            estimator=rand_est,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            random_state=42,
            n_jobs=1,
        )
        rand_search.fit(self.X_train, self.y_train)
        self.random_model = rand_search.best_estimator_
        self.random_best_params = {str(k): _to_native(v) for k, v in rand_search.best_params_.items()}
        self.random_metrics, self.random_score = self._compute_metrics(
            self.problem, self.random_model, self.X_test, self.y_test
        )

        grid_est = self._build_estimator(self.problem, self.algorithm)
        grid_search = GridSearchCV(
            estimator=grid_est,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=1,
        )
        grid_search.fit(self.X_train, self.y_train)
        self.grid_model = grid_search.best_estimator_
        self.grid_best_params = {str(k): _to_native(v) for k, v in grid_search.best_params_.items()}
        self.grid_metrics, self.grid_score = self._compute_metrics(
            self.problem, self.grid_model, self.X_test, self.y_test
        )

        return {
            "status": "positive",
            "scores": [self.random_score, self.grid_score],
            "original": {
                "score": self.baseline_score,
                "metrics": self.baseline_metrics,
                "params": self.fetch_parameters()["param"],
            },
            "random": {
                "score": self.random_score,
                "cv_score": round(float(rand_search.best_score_) * 100.0, 2),
                "metrics": self.random_metrics,
                "best_params": self.random_best_params,
            },
            "grid": {
                "score": self.grid_score,
                "cv_score": round(float(grid_search.best_score_) * 100.0, 2),
                "metrics": self.grid_metrics,
                "best_params": self.grid_best_params,
            },
        }

    def select_model(self, variant: str) -> Dict[str, Any]:
        v = variant.strip().lower()
        if v == "original" and self.baseline_model is not None:
            self.active_model = self.baseline_model
            self.active_metrics = self.baseline_metrics
        elif v == "random" and self.random_model is not None:
            self.active_model = self.random_model
            self.active_metrics = self.random_metrics
        elif v == "grid" and self.grid_model is not None:
            self.active_model = self.grid_model
            self.active_metrics = self.grid_metrics
        else:
            raise ValueError(f"Model variant '{variant}' is not available.")

        self.selected_variant = v
        return {
            "status": "positive",
            "selected_variant": self.selected_variant,
            "score": self.active_metrics.get("primary_score"),
        }

    # ------------------------------------------------------------------
    # Stage 6: Prediction & Inference Pipeline Replay
    # ------------------------------------------------------------------
    def _get_dropped_raw_columns(self) -> List[str]:
        dropped: List[str] = []
        for step in self.fitted_steps:
            if step["operation"] == "reduction":
                for col in step["columns"]:
                    if col not in dropped:
                        dropped.append(col)
        return dropped

    def _get_target_label_encoder(self) -> Optional[LabelEncoder]:
        if not self.target_column:
            return None
        for step in reversed(self.fitted_steps):
            if step["operation"] == "labelencode" and self.target_column in step.get("encoders", {}):
                return step["encoders"][self.target_column]
        return None

    def get_prediction_data(self) -> Dict[str, Any]:
        if self.active_model is None or self.raw_df is None or self.target_column is None:
            raise ValueError("No trained model available. Complete training before predicting.")

        dropped = self._get_dropped_raw_columns()
        raw_cols = [str(c) for c in self.raw_df.columns]
        used_raw_cols = [c for c in raw_cols if c != self.target_column and c not in dropped]

        input_fields: List[Dict[str, Any]] = []
        for col in used_raw_cols:
            series = self.raw_df[col]
            if is_numeric_dtype(series):
                clean = series.dropna().astype(float)
                default_val = round(float(clean.median()), 4) if len(clean) > 0 else 0.0
                input_fields.append(
                    {
                        "name": col,
                        "input_type": "number",
                        "dtype": str(series.dtype),
                        "default_value": default_val,
                        "min": round(float(clean.min()), 4) if len(clean) > 0 else None,
                        "max": round(float(clean.max()), 4) if len(clean) > 0 else None,
                    }
                )
            else:
                unique_vals = [str(v) for v in series.dropna().unique()[:50]]
                mode_vals = series.mode(dropna=True)
                default_val = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else (unique_vals[0] if unique_vals else "")
                input_fields.append(
                    {
                        "name": col,
                        "input_type": "select" if len(unique_vals) <= 50 and len(unique_vals) > 0 else "text",
                        "dtype": str(series.dtype),
                        "options": unique_vals,
                        "default_value": default_val,
                    }
                )

        return {
            "model_info": {
                "problem": self.problem,
                "algorithm": self.algorithm,
                "variant": self.selected_variant,
                "target": self.target_column,
                "score": self.active_metrics.get("primary_score"),
                "metrics": self.active_metrics,
            },
            "used_columns": used_raw_cols,
            "unused_columns": dropped,
            "model_feature_columns": self.feature_columns,
            "input_fields": input_fields,
        }

    def _transform_for_inference(self, raw_df_input: pd.DataFrame) -> pd.DataFrame:
        df = raw_df_input.copy()

        # Coerce raw numeric columns based on raw_df dtypes
        if self.raw_df is not None:
            for col in df.columns:
                if col in self.raw_df.columns and is_numeric_dtype(self.raw_df[col]):
                    df[col] = pd.to_numeric(df[col], errors="coerce")

        for step in self.fitted_steps:
            op = step["operation"]
            if op in ("dropna", "drop_duplicates"):
                continue

            if op in ("fillna", "fillna_mean", "fillna_median", "fillna_mode"):
                for col, val in step.get("fill_values", {}).items():
                    if col in df.columns:
                        df[col] = df[col].fillna(val)

            elif op == "labelencode":
                for col, encoder in step.get("encoders", {}).items():
                    if col not in df.columns:
                        continue
                    known = set(str(c) for c in encoder.classes_)
                    fallback = str(encoder.classes_[0])
                    vals = df[col].astype(str).apply(lambda x: x if x in known else fallback)
                    df[col] = encoder.transform(vals)

            elif op == "onehotencode":
                cols = [c for c in step["columns"] if c in df.columns]
                if len(cols) == len(step["columns"]):
                    encoder: OneHotEncoder = step["encoder"]
                    encoded = encoder.transform(df[cols].astype(str))
                    encoded_df = pd.DataFrame(encoded, columns=step["encoded_columns"], index=df.index)
                    df = pd.concat([df.drop(columns=cols), encoded_df], axis=1)

            elif op in ("standard_scale", "minmax_scale"):
                cols = [c for c in step["columns"] if c in df.columns]
                if len(cols) == len(step["columns"]):
                    scaler = step["scaler"]
                    df[cols] = scaler.transform(df[cols].astype(float))

            elif op == "reduction":
                cols = [c for c in step["columns"] if c in df.columns]
                if cols:
                    df = df.drop(columns=cols)

            elif op == "to_numeric":
                for col in step["columns"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")

            elif op == "to_string":
                for col in step["columns"]:
                    if col in df.columns:
                        df[col] = df[col].astype(str)

        if self.target_column and self.target_column in df.columns:
            df = df.drop(columns=[self.target_column])

        # Align exact feature column order expected by the trained model
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0.0
        df = df[self.feature_columns]

        if df.isna().any().any():
            missing_cols = [c for c in df.columns if df[c].isna().any()]
            raise ValueError(f"Missing or invalid values in feature(s): {', '.join(missing_cols)}")

        return df

    def predict_single(self, features: Dict[str, Any]) -> Dict[str, Any]:
        if self.active_model is None:
            raise ValueError("No trained model available.")

        schema = self.get_prediction_data()
        row = {col: features.get(col) for col in schema["used_columns"]}
        input_df = pd.DataFrame([row])
        X_infer = self._transform_for_inference(input_df)

        pred = self.active_model.predict(X_infer)[0]
        target_le = self._get_target_label_encoder()

        decoded_pred: Any = _to_native(pred)
        if target_le is not None:
            try:
                decoded_pred = str(target_le.inverse_transform([int(pred)])[0])
            except Exception:
                pass

        probabilities: Optional[List[Dict[str, Any]]] = None
        if self.problem == "Classification" and hasattr(self.active_model, "predict_proba"):
            probs = self.active_model.predict_proba(X_infer)[0]
            classes = getattr(self.active_model, "classes_", list(range(len(probs))))
            probabilities = []
            for cls_val, p in zip(classes, probs):
                label = _to_native(cls_val)
                if target_le is not None:
                    try:
                        label = str(target_le.inverse_transform([int(cls_val)])[0])
                    except Exception:
                        pass
                probabilities.append({"label": str(label), "probability": round(float(p) * 100.0, 2)})
            probabilities.sort(key=lambda item: item["probability"], reverse=True)

        return {
            "prediction": decoded_pred,
            "raw_prediction": _to_native(pred),
            "probabilities": probabilities,
            "model_variant": self.selected_variant,
            "algorithm": self.algorithm,
            "problem": self.problem,
            "target": self.target_column,
        }

    def predict_batch_csv(self, contents: bytes) -> Dict[str, Any]:
        if self.active_model is None:
            raise ValueError("No trained model available.")

        batch_df = self._decode_csv(contents)
        if batch_df.empty:
            raise ValueError("Uploaded CSV for prediction is empty.")

        X_infer = self._transform_for_inference(batch_df)
        preds = self.active_model.predict(X_infer)
        target_le = self._get_target_label_encoder()

        decoded_preds: List[Any] = []
        for pred in preds:
            val = _to_native(pred)
            if target_le is not None:
                try:
                    val = str(target_le.inverse_transform([int(pred)])[0])
                except Exception:
                    pass
            decoded_preds.append(val)

        out_df = batch_df.copy()
        out_col = f"predicted_{self.target_column or 'target'}"
        out_df[out_col] = decoded_preds
        return {
            "rows": int(len(out_df)),
            "prediction_column": out_col,
            "records": _df_to_records(out_df, limit=300),
            "csv": out_df.to_csv(index=False),
        }
