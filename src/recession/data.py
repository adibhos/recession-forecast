"""Download the raw series and load them into DuckDB.

FRED series come from the public ``fredgraph.csv`` endpoint (no key, no account). The S&P 500 comes from
Yahoo (``^GSPC``) through ``yfinance``. Everything is written under ``data/`` (git-ignored).
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

FRED_SERIES = ("GS10", "TB3MS", "BAA", "FEDFUNDS", "UNRATE", "PAYEMS", "INDPRO", "PERMIT", "USREC")
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
DATA = Path("data")
DB = DATA / "recession.duckdb"


def download_fred(series: str, dest: Path = DATA / "fred") -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(FRED_URL.format(series), headers={"User-Agent": "recession-forecast-research"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        text = resp.read().decode()
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] != 2 or len(df) < 100:
        raise ValueError(f"unexpected FRED response for {series}: {df.shape}")
    path = dest / f"{series}.csv"
    path.write_text(text)
    return path


def download_spx(dest: Path = DATA / "yahoo") -> Path:
    import yfinance as yf

    dest.mkdir(parents=True, exist_ok=True)
    hist = yf.Ticker("^GSPC").history(start="1927-12-01", auto_adjust=False)
    if hist.empty:
        raise ValueError("no ^GSPC data from Yahoo")
    out = pd.DataFrame({"date": hist.index.tz_localize(None).normalize(), "close": hist["Close"].to_numpy()})
    path = dest / "GSPC.csv"
    out.to_csv(path, index=False)
    return path


def read_fred(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["."])
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["series"] = path.stem
    return df.dropna(subset=["value"])[["series", "date", "value"]]


def load_db(db: Path | str = DB, data: Path = DATA) -> duckdb.DuckDBPyConnection:
    """(Re)build the raw tables ``fred_raw(series, date, value)`` and ``spx_daily(date, close)``."""
    con = duckdb.connect(str(db))
    fred = pd.concat([read_fred(data / "fred" / f"{s}.csv") for s in FRED_SERIES], ignore_index=True)
    spx = pd.read_csv(data / "yahoo" / "GSPC.csv", parse_dates=["date"])
    load_frames(con, fred, spx)
    return con


def load_frames(con: duckdb.DuckDBPyConnection, fred: pd.DataFrame, spx: pd.DataFrame) -> None:
    con.register("fred_df", fred)
    con.register("spx_df", spx)
    con.execute("CREATE OR REPLACE TABLE fred_raw AS SELECT series, CAST(date AS DATE) AS date, "
                "CAST(value AS DOUBLE) AS value FROM fred_df")
    con.execute("CREATE OR REPLACE TABLE spx_daily AS SELECT CAST(date AS DATE) AS date, "
                "CAST(close AS DOUBLE) AS close FROM spx_df")
    con.unregister("fred_df")
    con.unregister("spx_df")
