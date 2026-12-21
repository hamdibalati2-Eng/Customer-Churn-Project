from pathlib import Path
from hashlib import sha256
import pandas as pd

CSV = Path(__file__).resolve().parent / "data" / "Customer_Churn.csv"
EXPECTED_HASH = "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1"


def main():
    if sha256(CSV.read_bytes()).hexdigest() != EXPECTED_HASH:
        raise ValueError("Original CSV checksum mismatch")

    df = pd.read_csv(CSV)
    df.columns = [" ".join(name.split()) for name in df.columns]
    features = df.drop(columns="Churn")
    counts = df["Churn"].value_counts().sort_index()
    print("Shape:", df.shape, "| Inputs:", features.shape[1], "| Target: Churn")
    print(df.head().to_string(index=False))
    print(pd.DataFrame({"dtype": df.dtypes, "missing": df.isna().sum()}))
    print(pd.DataFrame({"count": counts, "percent": (100 * counts / len(df)).round(2)}))
    if df.shape != (3150, 14) or counts.to_dict() != {0: 2655, 1: 495}:
        raise ValueError("Unexpected shape or class counts")

    print("Extra exact rows:", df.duplicated().sum())
    print("All rows in repeated sets:", df.duplicated(keep=False).sum())
    print("Extra input rows:", features.duplicated().sum())
    groups = df.groupby(list(features.columns), dropna=False)["Churn"].nunique()
    print("Input groups with conflicting labels:", (groups > 1).sum())
    print(pd.crosstab(df["Age"], df["Age Group"]))

    for col in ["Call Failure", "Subscription Length", "Seconds of Use",
                "Frequency of use", "Frequency of SMS", "Distinct Called Numbers", "Customer Value"]:
        values = df[col]
        low, high = values.quantile([0.25, 0.75])
        margin = 1.5 * (high - low)
        print(col, "IQR flags:", (~values.between(low - margin, high + margin)).sum())
    print("Verification OK")


if __name__ == "__main__":
    main()
