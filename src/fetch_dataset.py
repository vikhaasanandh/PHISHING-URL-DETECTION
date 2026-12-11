"""Download and cache the UCI PhiUSIIL Phishing URL Dataset (ID 967)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATASET_PATH = DATA_DIR / "phiusiil_phishing_url.csv"


def fetch_and_save(output_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Fetch UCI PhiUSIIL dataset (id=967), combine features + target, and save CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        print(f"Dataset already cached at {output_path}")
        return pd.read_csv(output_path)

    print("Fetching UCI PhiUSIIL Phishing URL Dataset (id=967)...")
    dataset = fetch_ucirepo(id=967)
    df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} rows and {len(df.columns)} columns to {output_path}")
    return df


if __name__ == "__main__":
    df = fetch_and_save()
    print("\nColumns:", list(df.columns))
    print("\nShape:", df.shape)
    print("\nLabel distribution:\n", df["label"].value_counts(dropna=False))
    print("\nSample rows (URL, Domain, label):")
    cols = [c for c in ["URL", "Domain", "URLLength", "IsDomainIP", "NoOfOtherSpecialCharsInURL", "label"] if c in df.columns]
    print(df[cols].head(10).to_string(index=False))
