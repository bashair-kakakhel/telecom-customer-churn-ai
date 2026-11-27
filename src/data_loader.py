"""Download and load the IBM Telco Customer Churn dataset."""

from __future__ import annotations

import hashlib
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import DATA_RAW, DATASET_URL, RAW_CSV_NAME


def ensure_directories() -> Path:
    """Create the raw data directory if it does not exist."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    return DATA_RAW


def download_dataset(
    url: str = DATASET_URL,
    destination: Path | None = None,
    force: bool = False,
) -> Path:
    """
    Download the Telco Customer Churn CSV if missing.

    Parameters
    ----------
    url:
        Public URL of the CSV.
    destination:
        Local path for the downloaded file.
    force:
        Re-download even if the file already exists.

    Returns
    -------
    Path to the local CSV file.

    Raises
    ------
    FileNotFoundError
        If download fails and no local file is available.
    """
    ensure_directories()
    dest = destination or (DATA_RAW / RAW_CSV_NAME)

    if dest.exists() and not force:
        print(f"[data_loader] Using existing file: {dest}")
        return dest

    print(f"[data_loader] Downloading dataset from:\n  {url}")
    try:
        urllib.request.urlretrieve(url, dest)
    except (urllib.error.URLError, OSError) as exc:
        if dest.exists():
            print(f"[data_loader] Download failed ({exc}); using local copy.")
            return dest
        raise FileNotFoundError(
            f"Could not download dataset and no local file at {dest}. "
            "Place Telco-Customer-Churn.csv in data/raw/ and retry."
        ) from exc

    if not dest.exists() or dest.stat().st_size == 0:
        raise FileNotFoundError(f"Download produced an empty file: {dest}")

    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    print(f"[data_loader] Saved to {dest} ({dest.stat().st_size:,} bytes)")
    print(f"[data_loader] SHA-256: {digest}")
    return dest


def load_raw_data(path: Path | None = None) -> pd.DataFrame:
    """
    Load the raw Telco CSV into a DataFrame.

    Parameters
    ----------
    path:
        Optional path override. Downloads the file if needed.
    """
    csv_path = path or download_dataset()
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Loaded dataset is empty.")
    print(f"[data_loader] Loaded {len(df):,} rows × {df.shape[1]} columns")
    return df


def dataset_summary(df: pd.DataFrame) -> dict:
    """Return a compact summary useful for the dataset audit."""
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_per_column": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 3),
    }


if __name__ == "__main__":
    path = download_dataset()
    frame = load_raw_data(path)
    summary = dataset_summary(frame)
    print("Summary:", {k: summary[k] for k in ("rows", "columns", "duplicate_rows")})
