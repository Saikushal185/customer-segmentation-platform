#!/usr/bin/env bash
# Run the segmentation pipeline, then launch the dashboard.
set -e
cd "$(dirname "$0")"
if [ ! -f reports/customer_segments.csv ]; then
    python3 src/main.py
fi
python3 -m streamlit run dashboard/app.py
