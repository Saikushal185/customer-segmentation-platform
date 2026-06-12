"""End-to-end segmentation pipeline.

Run from the project root:
    python3 src/main.py

Steps: clean data -> RFM features -> choose k -> K-Means -> plots ->
customer table + executive business report.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features.rfm import build_rfm, log_transform, rfm_scores
from models.clustering import evaluate_k, fit_segments
from preprocessing.cleaner import clean_transactions, load_raw
from utils.logger import get_logger
from visualization import plots

log = get_logger("pipeline")

REPORT_DIR = ROOT / "reports" / "business_report"

RECOMMENDATIONS = {
    "Champions": "Reward with VIP perks, early access and referral incentives.",
    "Loyal Customers": "Upsell complementary products; invite to loyalty programme.",
    "Potential Loyalists": "Nurture with personalised offers and membership trials.",
    "At Risk": "Win-back campaigns: discounts, reminders and re-engagement emails.",
}


def write_report(seg, scores, best_k: int) -> None:
    """Generate the executive summary with live numbers."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    total_rev = seg["Monetary"].sum()
    by_seg = seg.groupby("Segment").agg(
        customers=("CustomerID", "count"), revenue=("Monetary", "sum"),
        avg_recency=("Recency", "mean"), avg_frequency=("Frequency", "mean"),
        avg_value=("Monetary", "mean"),
    ).sort_values("revenue", ascending=False)

    lines = [
        "# Executive Summary — Customer Segmentation\n",
        f"We segmented **{len(seg):,} customers** (total revenue **£{total_rev:,.0f}**) "
        f"into **{best_k} segments** using RFM analysis and K-Means clustering "
        f"(best silhouette score: {scores['silhouette'].max():.3f}).\n",
        "## Segments\n",
        "| Segment | Customers | Revenue | Avg recency (days) | Avg orders | Avg value |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in by_seg.iterrows():
        lines.append(f"| {name} | {r.customers:,.0f} | £{r.revenue:,.0f} | "
                     f"{r.avg_recency:.0f} | {r.avg_frequency:.1f} | £{r.avg_value:,.0f} |")

    top = by_seg.iloc[0]
    lines += [
        "\n## Key findings\n",
        f"- **{by_seg.index[0]}** generate £{top.revenue:,.0f} "
        f"({top.revenue / total_rev:.0%} of revenue) from only "
        f"{top.customers / len(seg):.0%} of customers.",
        f"- **At Risk** customers last purchased "
        f"{by_seg.loc['At Risk', 'avg_recency']:.0f} days ago on average — "
        "a clear churn signal.",
        "\n## Marketing recommendations\n",
    ]
    lines += [f"- **{s}** — {RECOMMENDATIONS[s]}" for s in by_seg.index]

    (REPORT_DIR / "executive_summary.md").write_text("\n".join(lines))
    log.info("Executive summary written to reports/business_report/")


def main() -> None:
    df = clean_transactions(load_raw())
    rfm = rfm_scores(build_rfm(df))
    features = log_transform(rfm)

    scores = evaluate_k(features)
    best_k = 4  # elbow + business interpretability; silhouette chart saved for review
    seg = fit_segments(rfm, features, k=best_k)
    seg.to_csv(ROOT / "reports" / "customer_segments.csv", index=False)

    for fig, name in [
        (plots.elbow_chart(scores), "elbow"),
        (plots.silhouette_chart(scores), "silhouette"),
        (plots.segment_distribution(seg), "segment_distribution"),
        (plots.revenue_by_segment(seg), "revenue_by_segment"),
        (plots.rfm_heatmap(seg), "rfm_heatmap"),
        (plots.cluster_scatter(seg), "cluster_scatter"),
        (plots.segment_comparison(seg), "segment_comparison"),
        (plots.clv_chart(seg), "clv"),
    ]:
        plots.save(fig, name)
    log.info("Saved 8 plots to reports/plots/")

    write_report(seg, scores, best_k)
    log.info("Pipeline complete.")


if __name__ == "__main__":
    main()
