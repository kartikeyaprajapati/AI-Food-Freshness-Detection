from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

df = pd.read_csv(DATASET_DIR / "prepared_data.csv")

df["target"] = (
    df["fruit"].astype(str) + "_" +
    df["freshness"].astype(str)
)

# One row per unique sample
samples = df[["sample_id", "target"]].drop_duplicates()

if samples["sample_id"].duplicated().any():
    raise ValueError("Duplicate sample labels found!")

# 80:20 stratified split
train_samples, test_samples = train_test_split(
    samples,
    test_size=0.20,
    random_state=42,
    stratify=samples["target"]
)

train_ids = set(train_samples["sample_id"])
test_ids = set(test_samples["sample_id"])

train_df = df[df["sample_id"].isin(train_ids)].copy()
test_df = df[df["sample_id"].isin(test_ids)].copy()

assert train_ids.isdisjoint(test_ids)

train_df.to_csv(DATASET_DIR / "train_data.csv", index=False)
test_df.to_csv(DATASET_DIR / "test_data.csv", index=False)

print("Train samples:", len(train_ids))
print("Test samples:", len(test_ids))
print("Overlap:", len(train_ids.intersection(test_ids)))

print("\nTRAIN DISTRIBUTION:")
print(train_samples["target"].value_counts())

print("\nTEST DISTRIBUTION:")
print(test_samples["target"].value_counts())

print("\n80:20 SPLIT COMPLETED!")