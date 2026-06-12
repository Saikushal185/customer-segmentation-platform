"""Streamlit Customer Segmentation Dashboard.

Run from the project root (after `python3 src/main.py`):
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visualization import plots

SEGMENTS_CSV = ROOT / "reports" / "customer_segments.csv"

st.set_page_config(page_title="Customer Segmentation", page_icon="🧩", layout="wide")
st.title("🧩 E-Commerce Customer Segmentation Platform")

if not SEGMENTS_CSV.exists():
    st.error("Segments not found. Run `python3 src/main.py` first.")
    st.stop()


@st.cache_data
def get_segments() -> pd.DataFrame:
    return pd.read_csv(SEGMENTS_CSV)


seg = get_segments()

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
sel = st.sidebar.multiselect("Segments", sorted(seg["Segment"].unique()),
                             default=sorted(seg["Segment"].unique()))
min_spend = st.sidebar.number_input("Min customer revenue (£)", 0, value=0, step=100)
fseg = seg[seg["Segment"].isin(sel) & (seg["Monetary"] >= min_spend)]

if fseg.empty:
    st.warning("No customers match the selected filters.")
    st.stop()

# ---------- KPI cards ----------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Customers", f"{len(fseg):,}")
c2.metric("Total Revenue", f"£{fseg['Monetary'].sum():,.0f}")
c3.metric("Avg CLV", f"£{fseg['Monetary'].mean():,.0f}")
c4.metric("Avg Orders", f"{fseg['Frequency'].mean():.1f}")
c5.metric("Avg Recency", f"{fseg['Recency'].mean():.0f} days")

st.divider()

# ---------- Segment explorer ----------
left, right = st.columns(2)
left.plotly_chart(plots.segment_distribution(fseg), use_container_width=True)
right.plotly_chart(plots.revenue_by_segment(fseg), use_container_width=True)

left2, right2 = st.columns(2)
left2.plotly_chart(plots.cluster_scatter(fseg), use_container_width=True)
right2.plotly_chart(plots.rfm_heatmap(fseg), use_container_width=True)

st.plotly_chart(plots.segment_comparison(fseg), use_container_width=True)

# ---------- Customer lookup ----------
st.subheader("🔎 Customer lookup")
cid = st.text_input("Customer ID", placeholder="e.g. 17850")
if cid:
    try:
        row = seg[seg["CustomerID"] == int(cid)]
    except ValueError:
        row = pd.DataFrame()
    if row.empty:
        st.warning("Customer not found.")
    else:
        st.dataframe(row, use_container_width=True)

# ---------- Download ----------
st.subheader("📥 Download report")
st.download_button("Download filtered segments (CSV)",
                   fseg.to_csv(index=False).encode(),
                   "customer_segments.csv", "text/csv")
