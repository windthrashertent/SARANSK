import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans, AgglomerativeClustering  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import silhouette_score, calinski_harabasz_score  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from pathlib import Path  # noqa: E402

from shared import database as db  # noqa: E402
from shared.models import ClusteringResult  # noqa: E402
from agents.agent_dataset.dataset_builder import build_dataset  # noqa: E402


def _prepare_features(df: pd.DataFrame) -> np.ndarray:
    materials = db.get_all_materials()
    texts = [m["text_content"] for m in materials if m["id"] in df["id"].values]

    tfidf = TfidfVectorizer(max_features=100, stop_words=None)
    text_features = tfidf.fit_transform(texts).toarray()

    numeric_cols = ["text_length", "word_count", "media_count", "compliance_ratio"]
    available = [c for c in numeric_cols if c in df.columns]
    numeric_data = df[available].fillna(0).values

    scaler = StandardScaler()
    numeric_scaled = scaler.fit_transform(numeric_data)

    features = np.hstack([numeric_scaled, text_features])
    return features


def cluster_parallel(df: pd.DataFrame, n_clusters: int = 3) -> ClusteringResult:
    if len(df) < n_clusters:
        n_clusters = max(2, len(df))

    features = _prepare_features(df)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(features)

    can_eval = len(set(labels)) > 1 and len(features) > len(set(labels))
    sil = silhouette_score(features, labels) if can_eval else 0.0
    ch = calinski_harabasz_score(features, labels) if can_eval else 0.0

    for i, mid in enumerate(df["id"].values):
        db.update_material(int(mid), cluster_parallel=int(labels[i]))

    return ClusteringResult(
        strategy="parallel",
        n_clusters=n_clusters,
        labels=labels.tolist(),
        silhouette=round(float(sil), 4),
        calinski_harabasz=round(float(ch), 4),
    )


def cluster_sequential(df: pd.DataFrame, n_clusters: int = 3) -> ClusteringResult:
    if len(df) < n_clusters:
        n_clusters = max(2, len(df))

    features = _prepare_features(df)
    model = AgglomerativeClustering(n_clusters=n_clusters)
    labels = model.fit_predict(features)

    can_eval = len(set(labels)) > 1 and len(features) > len(set(labels))
    sil = silhouette_score(features, labels) if can_eval else 0.0
    ch = calinski_harabasz_score(features, labels) if can_eval else 0.0

    for i, mid in enumerate(df["id"].values):
        db.update_material(int(mid), cluster_sequential=int(labels[i]))

    return ClusteringResult(
        strategy="sequential",
        n_clusters=n_clusters,
        labels=labels.tolist(),
        silhouette=round(float(sil), 4),
        calinski_harabasz=round(float(ch), 4),
    )


def cluster_complexity(df: pd.DataFrame, n_levels: int = 3) -> ClusteringResult:
    if len(df) < n_levels:
        n_levels = max(2, len(df))

    complexity_features = []
    for _, row in df.iterrows():
        complexity_features.append([
            row.get("text_length", 0),
            row.get("word_count", 0),
            row.get("media_count", 0),
        ])

    X = np.array(complexity_features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=n_levels, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)

    centroids_sum = []
    for c in range(n_levels):
        mask = labels == c
        centroids_sum.append((c, X_scaled[mask].mean()))
    centroids_sum.sort(key=lambda x: x[1])

    level_map = {}
    level_names = ["начальный", "средний", "продвинутый"]
    for rank, (cluster_id, _) in enumerate(centroids_sum):
        name = level_names[rank] if rank < len(level_names) else f"уровень_{rank}"
        level_map[cluster_id] = name

    mapped_labels = [level_map[lbl] for lbl in labels]

    can_eval = len(set(labels)) > 1 and len(X_scaled) > len(set(labels))
    sil = silhouette_score(X_scaled, labels) if can_eval else 0.0
    ch = calinski_harabasz_score(X_scaled, labels) if can_eval else 0.0

    for i, mid in enumerate(df["id"].values):
        db.update_material(int(mid), complexity_level=mapped_labels[i])

    return ClusteringResult(
        strategy="complexity",
        n_clusters=n_levels,
        labels=labels.tolist(),
        silhouette=round(float(sil), 4),
        calinski_harabasz=round(float(ch), 4),
    )


def visualize_clusters(df: pd.DataFrame, labels: list[int], title: str, save_path: str) -> str:
    features = _prepare_features(df)
    if features.shape[0] < 2:
        return ""

    perplexity = min(5, features.shape[0] - 1)
    tsne = TSNE(n_components=2, random_state=42, perplexity=max(1, perplexity))
    coords = tsne.fit_transform(features)

    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="viridis", alpha=0.7, s=60)
    plt.colorbar(scatter, ax=ax, label="Кластер")
    ax.set_title(title)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def evaluate_quality(result: ClusteringResult) -> str:
    sil = result.silhouette
    if sil > 0.5:
        verdict = "Хорошее"
    elif sil > 0.25:
        verdict = "Удовлетворительное"
    else:
        verdict = "Слабое"
    return (
        f"Стратегия: {result.strategy}, кластеров: {result.n_clusters}, "
        f"Silhouette: {sil:.4f}, Calinski-Harabasz: {result.calinski_harabasz:.2f} — "
        f"Качество: {verdict}"
    )


def run_all_clustering() -> dict:
    df = build_dataset()
    if df.empty or len(df) < 3:
        return {"status": "not_enough_data", "message": "Нужно минимум 3 материала"}

    r_par = cluster_parallel(df)
    r_seq = cluster_sequential(df)
    r_comp = cluster_complexity(df)

    reports_dir = Path(db.get_db_path()).parent.parent / "reports"

    visualize_clusters(
        df, r_par.labels,
        "Параллельное изучение",
        str(reports_dir / "cluster_parallel.png"),
    )
    visualize_clusters(
        df, r_seq.labels,
        "Последовательное изучение",
        str(reports_dir / "cluster_sequential.png"),
    )
    visualize_clusters(
        df, r_comp.labels,
        "По сложности",
        str(reports_dir / "cluster_complexity.png"),
    )

    return {
        "status": "ok",
        "parallel": {"verdict": evaluate_quality(r_par), "silhouette": r_par.silhouette},
        "sequential": {"verdict": evaluate_quality(r_seq), "silhouette": r_seq.silhouette},
        "complexity": {"verdict": evaluate_quality(r_comp), "silhouette": r_comp.silhouette},
    }
