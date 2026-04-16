import pandas as pd
import numpy as np


def analyze_features(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"features": [], "importance": {}, "stats": {}}

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    skip = {"id"}
    numeric_cols = [c for c in numeric_cols if c not in skip]

    stats = {}
    for col in numeric_cols:
        stats[col] = {
            "mean": float(df[col].mean()) if not df[col].isna().all() else 0.0,
            "std": float(df[col].std()) if not df[col].isna().all() else 0.0,
            "min": float(df[col].min()) if not df[col].isna().all() else 0.0,
            "max": float(df[col].max()) if not df[col].isna().all() else 0.0,
            "null_count": int(df[col].isna().sum()),
        }

    importance = _compute_variance_importance(df, numeric_cols)

    return {
        "features": numeric_cols,
        "importance": importance,
        "stats": stats,
    }


def _compute_variance_importance(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    importance = {}
    for col in cols:
        series = df[col].dropna()
        if len(series) < 2:
            importance[col] = 0.0
            continue
        var = series.var()
        mean = abs(series.mean())
        cv = (var ** 0.5) / mean if mean > 0 else var ** 0.5
        importance[col] = round(float(cv), 4)
    return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))


def describe_dataset(df: pd.DataFrame) -> str:
    if df.empty:
        return "Датасет пуст."

    lines = [
        f"Записей: {len(df)}",
        f"Признаков: {len(df.columns)}",
        f"Колонки: {', '.join(df.columns.tolist())}",
    ]

    if "subject" in df.columns:
        lines.append(
            f"Дисциплины: {df['subject'].nunique()} "
            f"({', '.join(df['subject'].unique()[:5])})"
        )
    if "moderation_verdict" in df.columns:
        lines.append(
            f"Статусы модерации: "
            f"{df['moderation_verdict'].value_counts().to_dict()}"
        )
    if "is_generated" in df.columns:
        gen = df["is_generated"].sum()
        lines.append(
            f"Сгенерированных: {gen} из {len(df)} "
            f"({gen/len(df)*100:.1f}%)"
        )
    if "text_length" in df.columns:
        lines.append(
            f"Длина текста: мин={df['text_length'].min()}, "
            f"макс={df['text_length'].max()}, "
            f"среднее={df['text_length'].mean():.0f}"
        )

    return "\n".join(lines)
