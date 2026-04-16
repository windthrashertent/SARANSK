import hashlib
import logging

import pandas as pd
from scipy import stats

from shared import database as db
from agents.agent_dataset.dataset_builder import build_dataset
from agents.agent_trainer.trainer import (
    _prepare_training_data,
    _compute_metrics,
    _data_hash,
    _save_model,
    _get_next_version,
)

logger = logging.getLogger(__name__)


def _get_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["text_length", "word_count", "annotation_length",
            "media_count", "is_generated", "has_previous", "has_next",
            "compliance_ratio", "compliant_count", "total_requirements"]
    available = [c for c in cols if c in df.columns]
    return df[available].fillna(0).copy()


def detect_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    threshold: float = 0.05,
) -> dict:
    ref_num = _get_numeric_df(reference_df)
    cur_num = _get_numeric_df(current_df)

    if ref_num.empty or cur_num.empty:
        return {"drift_detected": False, "drift_share": 0.0, "reason": "Недостаточно данных"}

    drifted = 0
    total_cols = len(ref_num.columns)
    details = {}
    for col in ref_num.columns:
        stat, p_value = stats.ks_2samp(ref_num[col].values, cur_num[col].values)
        is_drift = p_value < threshold
        details[col] = {
            "ks_stat": round(float(stat), 4),
            "p_value": round(float(p_value), 4),
            "drift": is_drift,
        }
        if is_drift:
            drifted += 1

    drift_share = drifted / total_cols if total_cols > 0 else 0.0
    drift_detected = drift_share > 0.5

    return {
        "drift_detected": drift_detected,
        "drift_share": round(drift_share, 4),
        "reason": f"Доля дрейфовых признаков: {drift_share:.2%} (KS-test, p<{threshold})",
        "details": details,
    }


def retrain_if_needed(model_name: str, target_col: str, force: bool = False) -> dict:
    df = build_dataset()
    if df.empty or len(df) < 4:
        return {"status": "skip", "reason": "Недостаточно данных"}

    latest = db.get_latest_model(model_name)

    if latest and not force:
        current_hash = hashlib.sha256(df.to_json().encode()).hexdigest()[:16]
        if latest.get("data_hash") == current_hash:
            return {"status": "skip", "reason": "Данные не изменились"}

    result = _prepare_training_data(df, target_col)
    if result[0] is None:
        return {"status": "skip", "reason": f"Недостаточно данных для {target_col}"}

    X_train, X_test, y_train, y_test, le = result

    if model_name == "parallel_model":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                              random_state=42, use_label_encoder=False,
                              eval_metric="mlogloss", verbosity=0)
    elif model_name == "sequential_model":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(iterations=100, depth=4, learning_rate=0.1,
                                   random_seed=42, verbose=0)
    else:
        from sklearn.ensemble import GradientBoostingClassifier
        model = GradientBoostingClassifier(n_estimators=100, max_depth=4,
                                           learning_rate=0.1, random_state=42)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    if hasattr(y_pred, "flatten"):
        y_pred = y_pred.flatten().astype(int)
    metrics = _compute_metrics(y_test, y_pred)
    metrics["model_type"] = type(model).__name__
    metrics["target"] = target_col

    d_hash = _data_hash(X_train, y_train)
    version = _get_next_version(model_name)
    fpath = _save_model(model, le, model_name, version, metrics, d_hash)

    logger.info(f"Retrained {model_name} v{version}: {metrics}")

    return {
        "status": "retrained",
        "model_name": model_name,
        "version": version,
        "metrics": metrics,
        "file_path": fpath,
    }


def retrain_from_scratch(model_name: str, target_col: str) -> dict:
    return retrain_if_needed(model_name, target_col, force=True)


def retrain_all_if_needed() -> dict:
    targets = [
        ("parallel_model", "cluster_parallel"),
        ("sequential_model", "cluster_sequential"),
        ("complexity_model", "complexity_level"),
    ]
    results = {}
    for model_name, target_col in targets:
        results[model_name] = retrain_if_needed(model_name, target_col)
    return results


def get_model_history(model_name: str) -> list[dict]:
    return db.get_all_model_versions(model_name)


def check_and_retrain() -> dict:
    df = build_dataset()
    if df.empty or len(df) < 10:
        return {"status": "skip", "reason": "Недостаточно данных для дрейф-анализа"}

    mid = len(df) // 2
    ref = df.iloc[:mid]
    cur = df.iloc[mid:]

    drift = detect_drift(ref, cur)
    if drift["drift_detected"]:
        logger.info(f"Drift detected: {drift['reason']}. Retraining...")
        retrain_results = retrain_all_if_needed()
        return {"drift": drift, "retrain": retrain_results}

    return {"drift": drift, "retrain": "Not needed"}
