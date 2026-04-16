from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def plot_moderation_distribution(df: pd.DataFrame, save_path: str) -> str:
    if df.empty or "moderation_verdict" not in df.columns:
        return ""
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df["moderation_verdict"].value_counts()
    colors = {
        "approved": "#2ecc71",
        "needs_review": "#f39c12",
        "rejected": "#e74c3c",
        "pending": "#95a5a6",
    }
    bar_colors = [colors.get(v, "#3498db") for v in counts.index]
    counts.plot(kind="bar", ax=ax, color=bar_colors)
    ax.set_title("Распределение результатов модерации")
    ax.set_xlabel("Решение")
    ax.set_ylabel("Количество")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_subjects_distribution(df: pd.DataFrame, save_path: str) -> str:
    if df.empty or "subject" not in df.columns:
        return ""
    fig, ax = plt.subplots(figsize=(8, 5))
    df["subject"].value_counts().plot(kind="barh", ax=ax, color="#3498db")
    ax.set_title("Распределение по дисциплинам")
    ax.set_xlabel("Количество материалов")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_text_length_histogram(df: pd.DataFrame, save_path: str) -> str:
    if df.empty or "text_length" not in df.columns:
        return ""
    fig, ax = plt.subplots(figsize=(8, 5))
    df["text_length"].hist(ax=ax, bins=20, color="#9b59b6", edgecolor="white")
    ax.set_title("Распределение длины текста")
    ax.set_xlabel("Символы")
    ax.set_ylabel("Количество")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_feature_importance(importance: dict, save_path: str) -> str:
    if not importance:
        return ""
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(importance.keys())[:10]
    values = [importance[n] for n in names]
    ax.barh(names, values, color="#e67e22")
    ax.set_title("Значимость признаков (CV)")
    ax.set_xlabel("Коэффициент вариации")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
