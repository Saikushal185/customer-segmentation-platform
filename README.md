# E-Commerce Customer Segmentation Platform

Production-quality customer segmentation using **RFM analysis** and **K-Means clustering** on the UCI Online Retail dataset (541k transactions), with a Streamlit dashboard.

## Business questions answered
1. Who are the most valuable customers? → **Champions** segment + CLV chart
2. Which customers are at risk of churning? → **At Risk** segment (high recency)
3. Which customers purchase frequently? → Frequency scores / segment comparison
4. Which customers generate the most revenue? → Revenue-by-segment analysis
5. Who should receive marketing campaigns? → Per-segment recommendations in the executive summary

## How to run
```bash
pip install -r requirements.txt
python3 src/main.py               # full pipeline: clean → RFM → cluster → plots → report
streamlit run dashboard/app.py    # interactive dashboard
```
Or simply `./run.sh`.

## Project structure
```
customer-segmentation-platform/
├── data/online_retail.csv        # UCI Online Retail dataset
├── notebooks/                    # exploration notebook
├── src/
│   ├── preprocessing/cleaner.py  # cleaning: NaNs, duplicates, cancellations
│   ├── features/rfm.py           # RFM features, quintile scores, log transform
│   ├── models/clustering.py      # K-Means, elbow + silhouette, model persistence
│   ├── visualization/plots.py    # 8 Plotly chart builders
│   ├── utils/logger.py           # shared logging
│   └── main.py                   # pipeline entry point
├── dashboard/app.py              # Streamlit dashboard (KPIs, explorer, lookup, downloads)
├── reports/
│   ├── plots/                    # generated charts (HTML/PNG)
│   ├── business_report/executive_summary.md
│   └── customer_segments.csv     # per-customer segment assignments
├── models/segmentation_model.joblib
├── requirements.txt
└── README.md
```

## Methodology
- Cleaning removes rows without CustomerID, duplicates, cancelled invoices (prefix `C`) and non-positive quantities/prices.
- RFM values are log-transformed and standardised before clustering.
- k is chosen via the Elbow Method and Silhouette Score (charts saved in `reports/plots/`); k=4 balances fit and business interpretability.
- Clusters are named by ranking mean revenue: Champions, Loyal Customers, Potential Loyalists, At Risk.
