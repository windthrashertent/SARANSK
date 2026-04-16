import hashlib
import pickle
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier

from shared import database as db
from shared.config import get_config
from agents.agent_dataset.dataset_builder import build_dataset

MODELS_DIR = None


def _get_models_dir() -> Path:
    global MODELS_DIR
    if MODELS_DIR is None:
        cfg = get_config()
        MODELS_DIR = Path(cfg.database.abs_path).parent.parent / "data" / "models"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR


def _prepare_training_data(df: pd.DataFrame, target_col: str):
    df = df.copy()
    df = df.dropna(subset=[target_col])
    df = df[df[target_col] != ""]
    if df.empty:
        return None, None, None, None, None

    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str))

    feature_cols = ["text_length", "word_count", "annotation_length",
                    "media_count", "is_generated", "has_previous", "has_next",
                    "compliance_ratio", "compliant_count", "total_requirements"]
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].fillna(0).values

    if len(X) < 4:
        return None, None, None, None, None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(set(y)) > 1 else None
    )
    return X_train, X_test, y_train, y_test, le


def _compute_metrics(y_true, y_pred) -> dict:
    avg = "weighted"
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred, average=avg, zero_division=0)), 4),
        "precision": round(float(precision_score(
            y_true, y_pred, average=avg, zero_division=0,
        )), 4),
        "recall": round(float(recall_score(
            y_true, y_pred, average=avg, zero_division=0,
        )), 4),
    }


def _data_hash(X, y) -> str:
    h = hashlib.sha256()
    h.update(X.tobytes())
    h.update(y.tobytes())
    return h.hexdigest()[:16]


def _save_model(model, le, model_name: str, version: int, metrics: dict, d_hash: str) -> str:
    models_dir = _get_models_dir()
    fname = f"{model_name}_v{version}.pkl"
    fpath = models_dir / fname
    with open(fpath, "wb") as f:
        pickle.dump({"model": model, "label_encoder": le}, f)
    db.insert_model_version(model_name, version, str(fpath), metrics, d_hash)
    return str(fpath)


def _load_model(file_path: str):
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["label_encoder"]


def _get_next_version(model_name: str) -> int:
    latest = db.get_latest_model(model_name)
    if latest is None:
        return 1
    return latest["version"] + 1


def train_parallel_model(df: pd.DataFrame | None = None) -> dict | None:
    if df is None:
        df = build_dataset()
    if "cluster_parallel" not in df.columns:
        return None

    result = _prepare_training_data(df, "cluster_parallel")
    if result[0] is None:
        return None
    X_train, X_test, y_train, y_test, le = result

    model = XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        random_state=42, use_label_encoder=False, eval_metric="mlogloss",
        verbosity=0,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = _compute_metrics(y_test, y_pred)
    metrics["model_type"] = "XGBClassifier"
    metrics["target"] = "cluster_parallel"

    d_hash = _data_hash(X_train, y_train)
    version = _get_next_version("parallel_model")
    fpath = _save_model(model, le, "parallel_model", version, metrics, d_hash)

    return {"model_name": "parallel_model", "version": version,
            "file_path": fpath, "metrics": metrics}


def train_sequential_model(df: pd.DataFrame | None = None) -> dict | None:
    if df is None:
        df = build_dataset()
    if "cluster_sequential" not in df.columns:
        return None

    result = _prepare_training_data(df, "cluster_sequential")
    if result[0] is None:
        return None
    X_train, X_test, y_train, y_test, le = result

    model = CatBoostClassifier(
        iterations=100, depth=4, learning_rate=0.1,
        random_seed=42, verbose=0,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = _compute_metrics(y_test, y_pred.flatten().astype(int))
    metrics["model_type"] = "CatBoostClassifier"
    metrics["target"] = "cluster_sequential"

    d_hash = _data_hash(X_train, y_train)
    version = _get_next_version("sequential_model")
    fpath = _save_model(model, le, "sequential_model", version, metrics, d_hash)

    return {"model_name": "sequential_model", "version": version,
            "file_path": fpath, "metrics": metrics}


def train_complexity_model(df: pd.DataFrame | None = None) -> dict | None:
    if df is None:
        df = build_dataset()
    if "complexity_level" not in df.columns:
        return None

    result = _prepare_training_data(df, "complexity_level")
    if result[0] is None:
        return None
    X_train, X_test, y_train, y_test, le = result

    model = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = _compute_metrics(y_test, y_pred)
    metrics["model_type"] = "GradientBoostingClassifier"
    metrics["target"] = "complexity_level"

    d_hash = _data_hash(X_train, y_train)
    version = _get_next_version("complexity_model")
    fpath = _save_model(model, le, "complexity_model", version, metrics, d_hash)

    return {"model_name": "complexity_model", "version": version,
            "file_path": fpath, "metrics": metrics}


def compare_models() -> dict:
    results = {}
    df = build_dataset()

    for name, trainer in [
        ("parallel_model", train_parallel_model),
        ("sequential_model", train_sequential_model),
        ("complexity_model", train_complexity_model),
    ]:
        r = trainer(df)
        if r:
            results[name] = r["metrics"]
        else:
            results[name] = {"status": "not_enough_data"}

    best = None
    best_f1 = -1
    for name, m in results.items():
        if isinstance(m, dict) and "f1" in m and m["f1"] > best_f1:
            best_f1 = m["f1"]
            best = name

    return {
        "models": results,
        "best_model": best,
        "best_f1": best_f1,
        "justification": (
            f"Лучшая модель: {best} с F1={best_f1:.4f} на holdout (20%)"
            if best else "Нет данных"
        ),
    }


def train_all() -> dict:
    return compare_models()
