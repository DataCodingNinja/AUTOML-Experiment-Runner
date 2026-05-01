# automl_pipeline.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
import joblib

MODEL_REGISTRY = {
    "logistic": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=42),
    "xgboost": XGBClassifier(use_label_encoder=False, eval_metric="logloss", n_estimators=100, verbosity=0),
    "lightgbm": LGBMClassifier(n_estimators=100, random_state=42)
}

def load_data(path="sample_tabular.csv"):
    df = pd.read_csv(path)
    return df

def build_preprocessor(df, numeric_features=None, categorical_features=None):
    if numeric_features is None:
        numeric_features = df.select_dtypes(include=["int64","float64"]).columns.tolist()
        numeric_features = [c for c in numeric_features if c not in ("churn",)]
    if categorical_features is None:
        categorical_features = df.select_dtypes(include=["object","category"]).columns.tolist()
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ], remainder="drop")
    return preprocessor, numeric_features, categorical_features

def run_models(df, target="churn", test_size=0.2, random_state=42, models=None):
    if models is None:
        models = ["logistic", "random_forest", "xgboost", "lightgbm"]
    X = df.drop(columns=[target, "customer_id"], errors="ignore")
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    preprocessor, num_feats, cat_feats = build_preprocessor(X)
    results = {}
    for name in models:
        model = MODEL_REGISTRY[name]
        pipe = Pipeline(steps=[("pre", preprocessor), ("clf", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:,1] if hasattr(pipe, "predict_proba") else pipe.decision_function(X_test)
        res = {
            "accuracy": accuracy_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, probs),
            "f1": f1_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds)
        }
        results[name] = {"metrics": res, "model": pipe}
    # pick best by roc_auc
    best_name = max(results.keys(), key=lambda n: results[n]["metrics"]["roc_auc"])
    best_model = results[best_name]["model"]
    # return summary (without heavy objects) and models separately
    summary = {n: results[n]["metrics"] for n in results}
    return summary, results, best_name, best_model

def save_model(pipeline, path="best_model.joblib"):
    joblib.dump(pipeline, path)
    return path
