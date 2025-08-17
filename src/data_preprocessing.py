import os
import numpy as np
import pandas as pd

def load_power_data(path: str, sep: str = ";", resample_rule: str = "1h") -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path, sep=sep, low_memory=False)

    if not {"Date", "Time"}.issubset(df.columns):
        raise ValueError("Expected 'Date' and 'Time' columns in the input file (semicolon-separated).")

    # Merge and parse timestamp
    df["DateTime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )
    df = df.drop(columns=["Date", "Time"])
    df = df.dropna(subset=["DateTime"]).set_index("DateTime").sort_index()

    # Convert numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Keep numeric columns only
    num_df = df.select_dtypes(include=[np.number])

    # Hourly resample & drop NaNs
    num_df = num_df.resample(resample_rule).mean().dropna(how="any")

    # Feature engineering
    num_df["hour"] = num_df.index.hour
    num_df["dow"] = num_df.index.dayofweek
    num_df["is_weekend"] = (num_df["dow"].isin([5, 6])).astype(int)
    num_df["sin_hour"] = np.sin(2 * np.pi * num_df["hour"] / 24.0)
    num_df["cos_hour"] = np.cos(2 * np.pi * num_df["hour"] / 24.0)

    return num_df
