"""
Expense Data Cleaning & Exploratory Analysis
Uses Python, NumPy, Pandas and Matplotlib.
Run: python expense_analysis.py
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REQUIRED_COLUMNS = ["date", "category", "description", "amount", "payment_method"]

def clean_expenses(data: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of an expense DataFrame.

    Rules:
    - Require the expected columns.
    - Remove exact duplicate rows.
    - Parse dates; rows with invalid/missing dates are excluded.
    - Convert amount to numeric; negative or non-numeric amounts are excluded.
    - Impute missing amounts with the median of valid amounts (0 if none exist).
    - Fill missing category/description/payment method with explicit labels.
    - Trim whitespace and standardize category/payment text.
    """
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(missing_columns))

    df = data[REQUIRED_COLUMNS].copy()
    df = df.drop_duplicates().copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df.loc[df["amount"] < 0, "amount"] = np.nan
    # Missing and invalid amounts are imputed using the median of valid values.
    valid_amounts = df["amount"].dropna()
    median_amount = float(np.median(valid_amounts)) if not valid_amounts.empty else 0.0
    df["amount"] = df["amount"].fillna(median_amount)

    for col, fallback in [
        ("category", "Uncategorized"),
        ("description", "No description"),
        ("payment_method", "Unknown"),
    ]:
        df[col] = df[col].fillna(fallback).astype(str).str.strip()
        df.loc[df[col].eq(""), col] = fallback

    df["category"] = df["category"].str.title()
    df["payment_method"] = df["payment_method"].str.title()
    df["amount"] = df["amount"].astype(float)
    df = df.sort_values(["date", "category", "description"]).reset_index(drop=True)
    return df

def analyze_and_save(input_path: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(input_path)
    clean_df = clean_expenses(raw_df)
    clean_df.to_csv(output_dir / "clean.csv", index=False, date_format="%Y-%m-%d")

    category_totals = (
        clean_df.groupby("category", as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
    )
    category_totals.to_csv(output_dir / "category_totals.csv", index=False)

    plt.figure(figsize=(9, 5))
    plt.bar(category_totals["category"], category_totals["amount"])
    plt.title("Total Expenses by Category")
    plt.xlabel("Expense Category")
    plt.ylabel("Total Amount")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(output_dir / "category_expenses.png", dpi=160)
    plt.close()

    print("=== Expense Data Summary ===")
    print(f"Raw records: {len(raw_df)}")
    print(f"Clean records: {len(clean_df)}")
    print(f"Total recorded expense: {clean_df['amount'].sum():.2f}")
    print(f"Average expense: {clean_df['amount'].mean():.2f}")
    print("\nCategory-wise totals:")
    print(category_totals.to_string(index=False))
    print(f"\nSaved cleaned data and analysis outputs in: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean and analyze fictional expense data.")
    parser.add_argument("--input", default="expenses.csv", help="Path to original CSV")
    parser.add_argument("--output-dir", default=".", help="Directory for generated outputs")
    args = parser.parse_args()
    analyze_and_save(Path(args.input), Path(args.output_dir))
