"""RFM (Recency, Frequency, Monetary) feature engineering."""

import numpy as np
import pandas as pd

from utils.logger import get_logger

log = get_logger("features")


def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned transactions into one RFM row per customer.

    Recency   = days since the customer's last purchase (vs. dataset end).
    Frequency = number of distinct invoices.
    Monetary  = total revenue.
    """
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda s: (snapshot - s.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
    ).reset_index()
    log.info("Built RFM table for %d customers", len(rfm))
    return rfm


def rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    """Add 1-5 quintile scores (5 = best) and a combined RFM score."""
    out = rfm.copy()
    out["R_score"] = pd.qcut(out["Recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    out["F_score"] = pd.qcut(out["Frequency"].rank(method="first"), 5,
                             labels=[1, 2, 3, 4, 5]).astype(int)
    out["M_score"] = pd.qcut(out["Monetary"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["RFM_score"] = out[["R_score", "F_score", "M_score"]].sum(axis=1)
    return out


def log_transform(rfm: pd.DataFrame) -> pd.DataFrame:
    """Log-transform the skewed RFM values for clustering."""
    feats = rfm[["Recency", "Frequency", "Monetary"]].copy()
    return np.log1p(feats)
