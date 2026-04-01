from __future__ import annotations

from collections import Counter
from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_NAME = "dataset.csv"
KEYWORD_COLUMNS = ["keyword_1", "keyword_2", "keyword_3"]
REQUIRED_COLUMNS = KEYWORD_COLUMNS + ["genre"]


def load_dataset(dataset_path: str | Path = DATASET_NAME) -> pd.DataFrame:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place the CSV in the project root or pass a custom path."
        )

    df = pd.read_csv(path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    df["combined_keywords"] = (
        df[KEYWORD_COLUMNS]
        .fillna("")
        .apply(lambda row: " ".join(row.values.astype(str)).strip(), axis=1)
    )
    return df


def build_vocabulary(texts: list[str]) -> list[str]:
    return sorted({word for text in texts for word in text.split()})


def bag_of_words(texts: list[str], vocabulary: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    vocabulary = vocabulary or build_vocabulary(texts)
    vectors = []
    for text in texts:
        word_count = Counter(text.split())
        vector = [word_count.get(word, 0) for word in vocabulary]
        vectors.append(vector)
    return np.array(vectors, dtype=float), vocabulary


def compute_tf(text: str) -> dict[str, float]:
    words = text.split()
    if not words:
        return {}
    word_count = Counter(words)
    total_words = len(words)
    return {word: count / total_words for word, count in word_count.items()}


def compute_idf(texts: list[str], vocabulary: list[str]) -> dict[str, float]:
    total_docs = len(texts)
    idf_values = {}
    for word in vocabulary:
        doc_count = sum(1 for text in texts if word in text.split())
        idf_values[word] = math.log((total_docs + 1) / (doc_count + 1)) + 1
    return idf_values


def compute_tfidf(texts: list[str], vocabulary: list[str]) -> np.ndarray:
    idf_values = compute_idf(texts, vocabulary)
    vectors = []
    for text in texts:
        tf_values = compute_tf(text)
        vector = [tf_values.get(word, 0) * idf_values[word] for word in vocabulary]
        vectors.append(vector)
    return np.array(vectors, dtype=float)


def pca(X: np.ndarray, n_components: int = 2) -> np.ndarray:
    if X.ndim != 2:
        raise ValueError("PCA expects a 2D matrix.")
    if X.shape[0] < 2:
        return X[:, :n_components]

    X_meaned = X - np.mean(X, axis=0)
    cov_matrix = np.cov(X_meaned, rowvar=False)
    cov_matrix = np.atleast_2d(cov_matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sorted_indices[:n_components]]
    return np.dot(X_meaned, eigenvectors)


def k_means(X: np.ndarray, k: int = 3, max_iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    if len(X) < k:
        raise ValueError("Number of clusters cannot exceed the number of samples.")

    np.random.seed(42)
    centroids = X[np.random.choice(range(X.shape[0]), k, replace=False)]
    for _ in range(max_iters):
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        clusters = np.argmin(distances, axis=1)
        new_centroids = np.array([X[clusters == i].mean(axis=0) for i in range(k)])
        if np.allclose(centroids, new_centroids, equal_nan=True):
            break
        centroids = new_centroids
    return centroids, clusters


class MusicClusteringProject:
    def __init__(self, dataset_path: str | Path = DATASET_NAME, k: int = 3) -> None:
        self.dataset_path = Path(dataset_path)
        self.k = k
        self.df: pd.DataFrame | None = None
        self.vocabulary: list[str] = []
        self.centroids: np.ndarray | None = None
        self.clusters: np.ndarray | None = None
        self.embeddings: np.ndarray | None = None

    def fit(self) -> "MusicClusteringProject":
        self.df = load_dataset(self.dataset_path)
        texts = self.df["combined_keywords"].tolist()
        bow_vectors, self.vocabulary = bag_of_words(texts)
        tfidf_vectors = compute_tfidf(texts, self.vocabulary)

        bow_pca = pca(bow_vectors)
        tfidf_pca = pca(tfidf_vectors)
        self.embeddings = (bow_pca + tfidf_pca) / 2
        self.centroids, self.clusters = k_means(self.embeddings, self.k)
        return self

    def predict_cluster(self, keywords: list[str]) -> int:
        if self.centroids is None or not self.vocabulary:
            raise RuntimeError("Fit the project pipeline before prediction.")

        new_text = " ".join(keywords).strip()
        bow_vector, _ = bag_of_words([new_text], self.vocabulary)
        tfidf_vector = compute_tfidf([new_text], self.vocabulary)
        projected_point = ((bow_vector + tfidf_vector) / 2)[:, : self.centroids.shape[1]]
        distances = np.linalg.norm(projected_point - self.centroids, axis=1)
        return int(np.argmin(distances))

    def plot_clusters(self) -> None:
        if self.embeddings is None or self.clusters is None:
            raise RuntimeError("Fit the project pipeline before plotting.")

        plt.figure(figsize=(10, 6))
        colors = ["#FF5733", "#33A1FF", "#2ECC71", "#F1C40F", "#9B59B6"]
        for cluster_idx in range(self.k):
            cluster_points = self.embeddings[self.clusters == cluster_idx]
            plt.scatter(
                cluster_points[:, 0],
                cluster_points[:, 1],
                label=f"Cluster {cluster_idx}",
                color=colors[cluster_idx % len(colors)],
                alpha=0.7,
            )
        plt.title("Music Keyword Clustering")
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def summary(self) -> str:
        if self.df is None or self.embeddings is None:
            raise RuntimeError("Fit the project pipeline before requesting a summary.")
        return (
            f"Loaded {len(self.df)} rows from '{self.dataset_path.name}'. "
            f"Generated embeddings with shape {self.embeddings.shape} using {self.k} clusters."
        )


def main() -> None:
    project = MusicClusteringProject().fit()
    print(project.summary())
    prediction = project.predict_cluster(["piano", "calm", "slow"])
    print(f"Sample prediction for ['piano', 'calm', 'slow']: Cluster {prediction}")
    project.plot_clusters()


if __name__ == "__main__":
    main()
