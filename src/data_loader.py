"""
Loading and validating feedback data.

Every input path (sample file, CSV upload, pasted text) ends up as a
pandas DataFrame with the same standard columns, so the rest of the app
never has to care where the data came from.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

# Limits keep the app fast and the API bill predictable.
MAX_ROWS = 2000
MAX_UPLOAD_MB = 5
MIN_TEXT_LENGTH = 3
MAX_TEXT_LENGTH = 2000

# Column names we accept for the feedback text (case-insensitive).
TEXT_COLUMN_CANDIDATES = ["feedback_text", "feedback", "comment", "comments", "response", "text"]

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_feedback.csv"


class DataValidationError(ValueError):
    """Raised when user data can't be used. The message is shown in the UI."""


def find_text_column(columns) -> str | None:
    """Return the first column that looks like it holds feedback text."""
    lookup = {str(c).strip().lower(): c for c in columns}
    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in lookup:
            return lookup[candidate]
    return None


def clean_feedback_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize a raw DataFrame:
    - rename the text column to `feedback_text`
    - drop empty / too-short comments and trim very long ones
    - parse an optional `date` column
    - add `feedback_id` if missing
    """
    if df is None or df.empty:
        raise DataValidationError("The file is empty. Add at least one row of feedback.")

    text_col = find_text_column(df.columns)
    if text_col is None:
        accepted = ", ".join(TEXT_COLUMN_CANDIDATES)
        raise DataValidationError(
            f"Couldn't find a feedback column. Rename one column to one of: {accepted}. "
            f"Columns found: {', '.join(map(str, df.columns))}."
        )

    df = df.rename(columns={text_col: "feedback_text"}).copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    df["feedback_text"] = df["feedback_text"].astype("string").str.strip()
    df = df[df["feedback_text"].notna() & (df["feedback_text"].str.len() >= MIN_TEXT_LENGTH)]
    if df.empty:
        raise DataValidationError("All feedback rows were blank or too short to analyze.")

    if len(df) > MAX_ROWS:
        raise DataValidationError(f"Too many rows ({len(df):,}). The limit is {MAX_ROWS:,} per analysis.")

    df["feedback_text"] = df["feedback_text"].str.slice(0, MAX_TEXT_LENGTH).astype(str)

    if "date" in df.columns:
        # Invalid dates become NaT instead of crashing; trend chart skips them.
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    if "feedback_id" not in df.columns:
        df.insert(0, "feedback_id", [f"FB-{i:04d}" for i in range(1, len(df) + 1)])

    return df.reset_index(drop=True)


def load_sample_data() -> pd.DataFrame:
    """Load the bundled synthetic dataset."""
    if not SAMPLE_PATH.exists():
        raise DataValidationError("Sample dataset is missing. Run scripts/generate_sample_data.py.")
    return clean_feedback_frame(pd.read_csv(SAMPLE_PATH))


def load_csv(file_bytes: bytes) -> pd.DataFrame:
    """Parse an uploaded CSV (given as raw bytes) with friendly error messages."""
    if not file_bytes:
        raise DataValidationError("The uploaded file is empty.")
    if len(file_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise DataValidationError(f"File is larger than {MAX_UPLOAD_MB} MB.")
    try:
        text = file_bytes.decode("utf-8-sig")  # utf-8-sig also strips Excel's BOM
    except UnicodeDecodeError:
        try:
            text = file_bytes.decode("latin-1")
        except UnicodeDecodeError as exc:  # pragma: no cover - latin-1 decodes anything
            raise DataValidationError("Couldn't read the file. Save it as UTF-8 CSV.") from exc
    try:
        df = pd.read_csv(io.StringIO(text))
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("The CSV has no data.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"The file isn't a valid CSV: {exc}") from exc
    return clean_feedback_frame(df)


def load_text(raw: str) -> pd.DataFrame:
    """Turn pasted text (one comment per line) into a DataFrame."""
    if raw is None or not raw.strip():
        raise DataValidationError("Paste at least one comment (one per line).")
    lines = [line.strip(" -•\t") for line in raw.splitlines()]
    return clean_feedback_frame(pd.DataFrame({"feedback_text": [l for l in lines if l]}))
