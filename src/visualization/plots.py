"""Plotly visualisations for the segmentation platform."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PLOTS_DIR = Path(__file__).resolve().parents[2] / "reports" / "plots"
TEMPLATE = "plotly_white"


def save(fig: go.Figure, name: str) -> None:
    """Write a figure to reports/plots as interactive HTML (PNG if kaleido works)."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(PLOTS_DIR / f"{name}.html", include_plotlyjs="cdn")
    try:
        fig.write_image(PLOTS_DIR / f"{name}.png", scale=2)
    except Exception:
        pass  # PNG export is optional; HTML always works.


def elbow_chart(scores: pd.DataFrame) -> go.Figure:
    fig = px.line(scores, x="k", y="inertia", markers=True, template=TEMPLATE,
                  title="Elbow Method — inertia vs number of clusters")
    return fig


def silhouette_chart(scores: pd.DataFrame) -> go.Figure:
    fig = px.bar(scores, x="k", y="silhouette", template=TEMPLATE,
                 title="Silhouette score by number of clusters")
    return fig


def segment_distribution(seg: pd.DataFrame) -> go.Figure:
    counts = seg["Segment"].value_counts().reset_index()
    return px.pie(counts, names="Segment", values="count", hole=0.45,
                  template=TEMPLATE, title="Customer distribution by segment")


def revenue_by_segment(seg: pd.DataFrame) -> go.Figure:
    rev = seg.groupby("Segment", as_index=False)["Monetary"].sum().sort_values(
        "Monetary", ascending=False)
    return px.bar(rev, x="Segment", y="Monetary", template=TEMPLATE,
                  title="Total revenue by segment", labels={"Monetary": "Revenue (£)"})


def rfm_heatmap(seg: pd.DataFrame) -> go.Figure:
    """Mean R/F/M score per segment, normalised 0-1 per metric."""
    mean = seg.groupby("Segment")[["R_score", "F_score", "M_score"]].mean()
    norm = (mean - mean.min()) / (mean.max() - mean.min())
    return px.imshow(norm.round(2), text_auto=True, color_continuous_scale="Blues",
                     template=TEMPLATE, title="RFM profile heatmap (normalised)")


def cluster_scatter(seg: pd.DataFrame) -> go.Figure:
    return px.scatter(seg, x="Recency", y="Monetary", color="Segment",
                      size="Frequency", log_y=True, template=TEMPLATE, opacity=0.6,
                      title="Recency vs Monetary by segment (size = frequency)")


def segment_comparison(seg: pd.DataFrame) -> go.Figure:
    mean = seg.groupby("Segment", as_index=False)[["Recency", "Frequency", "Monetary"]].mean()
    melted = mean.melt(id_vars="Segment", var_name="Metric", value_name="Mean")
    fig = px.bar(melted, x="Metric", y="Mean", color="Segment", barmode="group",
                 template=TEMPLATE, title="Segment comparison — mean RFM values")
    fig.update_yaxes(type="log")
    return fig


def clv_chart(seg: pd.DataFrame) -> go.Figure:
    """Simple CLV proxy: average revenue per customer per segment."""
    clv = seg.groupby("Segment", as_index=False)["Monetary"].mean().sort_values(
        "Monetary", ascending=False)
    return px.bar(clv, x="Segment", y="Monetary", template=TEMPLATE,
                  title="Customer lifetime value (avg revenue per customer)",
                  labels={"Monetary": "Avg revenue (£)"})
