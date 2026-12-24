
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"


def combine(sensor_file, image_file, output_file):

    sensor_df = pd.read_csv(sensor_file)
    image_df = pd.read_csv(image_file)

    print("\nSensor samples:", len(sensor_df))
    print("Image samples:", len(image_df))

    # Verify sample IDs
    sensor_ids = set(sensor_df["sample_id"])
    image_ids = set(image_df["sample_id"])

    if sensor_ids != image_ids:
        raise ValueError(
            f"Sample mismatch!\n"
            f"Missing images: {sensor_ids - image_ids}\n"
            f"Missing sensor data: {image_ids - sensor_ids}"
        )

    # Verify labels
    labels = sensor_df[["sample_id", "target"]].merge(
        image_df[["sample_id", "target"]],
        on="sample_id",
        suffixes=("_sensor", "_image")
    )

    if not (labels["target_sensor"] == labels["target_image"]).all():
        raise ValueError("Target labels mismatch!")

    # Keep sensor features
    sensor_features = sensor_df.drop(
        columns=["fruit", "freshness", "target"],
        errors="ignore"
    )

    # Keep image features
    image_features = image_df.drop(
        columns=["fruit", "freshness", "target", "image_count"],
        errors="ignore"
    )

    # Combine using sample_id
    combined = sensor_features.merge(
        image_features,
        on="sample_id",
        how="inner",
        validate="one_to_one"
    )

    # Add target labels
    combined = combined.merge(
        sensor_df[["sample_id", "fruit", "freshness", "target"]],
        on="sample_id",
        how="left"
    )

    combined.to_csv(output_file, index=False)

    print("\nFusion successful!")
    print("Total samples:", len(combined))
    print("Total features:", len(combined.columns) - 4)
    print("Saved:", output_file)


print("\n========== TRAIN FUSION ==========")

combine(
    DATASET_DIR / "train_sensor_features.csv",
    DATASET_DIR / "train_image_features.csv",
    DATASET_DIR / "train_fused_features.csv"
)

print("\n========== TEST FUSION ==========")

combine(
    DATASET_DIR / "test_sensor_features.csv",
    DATASET_DIR / "test_image_features.csv",
    DATASET_DIR / "test_fused_features.csv"
)

print("\nALL FUSION COMPLETED!")
