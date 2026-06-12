"""Load and clean the Online Retail transactions dataset."""

from pathlib import Path

import pandas as pd

from utils.logger import get_logger

log = get_logger("preprocessing")

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "online_retail.csv"


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV (latin-1 because product descriptions contain symbols)."""
    df = pd.read_csv(path, encoding="latin-1")
    log.info("Loaded %d raw transactions", len(df))
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Clean transactions: drop bad rows, cancellations and duplicates.

    Rules:
    - Rows without a CustomerID cannot be segmented -> dropped.
    - Invoices starting with 'C' are cancellations -> dropped.
    - Quantity/UnitPrice must be positive for a valid sale.
    """
    before = len(df)
    df = df.dropna(subset=["CustomerID"]).copy()
    df = df.drop_duplicates()
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    df["CustomerID"] = df["CustomerID"].astype(int)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="mixed")
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    log.info("Cleaned: %d -> %d rows (%d customers)",
             before, len(df), df["CustomerID"].nunique())
    return df
