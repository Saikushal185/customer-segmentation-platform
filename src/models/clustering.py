"""K-Means customer segmentation with elbow + silhouette selection."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from utils.logger import get_logger

log = get_logger("models")

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"

# Business-friendly names, assigned by ranking clusters on mean monetary value.
SEGMENT_NAMES = ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk"]


def evaluate_k(features: pd.DataFrame, k_range: range = range(2, 9)) -> pd.DataFrame:
    """Compute inertia (elbow) and silhouette score for each k."""
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_)})
        log.info("k=%d inertia=%.0f silhouette=%.3f", k, *list(rows[-1].values())[1:])
    return pd.DataFrame(rows)


def fit_segments(rfm: pd.DataFrame, features: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    """Fit final K-Means, label customers, persist the model bundle."""
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)

    out = rfm.copy()
    out["Cluster"] = km.labels_

    # Rank clusters by average revenue so names are meaningful, not arbitrary.
    order = out.groupby("Cluster")["Monetary"].mean().sort_values(ascending=False).index
    name_map = {cluster: SEGMENT_NAMES[i] for i, cluster in enumerate(order)}
    out["Segment"] = out["Cluster"].map(name_map)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"kmeans": km, "scaler": scaler, "segment_names": name_map},
                MODEL_DIR / "segmentation_model.joblib")
    log.info("Saved model with %d segments to models/", k)
    return out
