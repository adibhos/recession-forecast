"""Run the SQL feature pipeline and hand the result to pandas."""

from __future__ import annotations

from importlib import resources

import duckdb
import pandas as pd

ALL = ("term", "credit", "ff_change", "stocks", "sahm", "payrolls", "indpro", "permits")
FINANCIAL = ("term", "credit", "ff_change", "stocks")


def build_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Create the ``monthly`` and ``features`` tables and return ``features`` indexed by month."""
    sql = resources.files("recession").joinpath("features.sql").read_text()
    con.execute(sql)
    df = con.execute("SELECT * FROM features ORDER BY month").df()
    df["month"] = pd.to_datetime(df["month"])
    return df.set_index("month")
