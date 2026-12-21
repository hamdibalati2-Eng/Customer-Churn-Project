import pandas as pd
from pathlib import Path

data = Path(__file__).resolve().parent / "data"

df = pd.read_csv(data / "Customer_Churn.csv")

split = pd.read_csv(data / "split.csv")

train_data = df.iloc[
    split.loc[split["fold"] >= 0, "row"]
]

test_data = df.iloc[
    split.loc[split["fold"] == -1, "row"]
]

train_data.to_csv(
    data / "Train_Data.csv",
    index=False
)

test_data.to_csv(
    data / "Test_Data.csv",
    index=False
)

print("Total Data:", len(df))
print("Training Data:", len(train_data))
print("Testing Data:", len(test_data))

print("\nTraining Distribution:")
print(train_data["Churn"].value_counts())

print("\nTesting Distribution:")
print(test_data["Churn"].value_counts())