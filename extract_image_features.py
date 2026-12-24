
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import cv2

from PIL import Image
from torchvision import models


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"

IMAGE_DIR = BASE_DIR / "readings" / "images"

TRAIN_FILE = DATASET_DIR / "train_sensor_features.csv"
TEST_FILE = DATASET_DIR / "test_sensor_features.csv"

TRAIN_OUTPUT = DATASET_DIR / "train_image_features.csv"
TEST_OUTPUT = DATASET_DIR / "test_image_features.csv"


# ==========================================
# 2. DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 3. LOAD MOBILENETV2
# ==========================================

print("\nLoading MobileNetV2 model...")

weights = models.MobileNet_V2_Weights.DEFAULT

model = models.mobilenet_v2(weights=weights)

# Remove classification layer
model.classifier = torch.nn.Identity()

model = model.to(device)
model.eval()

print("MobileNetV2 loaded successfully!")


# ==========================================
# 4. IMAGE TRANSFORMATION
# ==========================================

preprocess = weights.transforms()


# ==========================================
# 5. LIGHTING NORMALIZATION
# ==========================================

def normalize_lighting(image):

    image_np = np.array(image.convert("RGB"))

    # Convert RGB to LAB
    lab = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2LAB
    )

    l_channel, a_channel, b_channel = cv2.split(lab)

    # Percentile-based brightness normalization
    low = np.percentile(l_channel, 5)
    high = np.percentile(l_channel, 95)

    if high > low:

        l_normalized = (
            (l_channel.astype(np.float32) - low)
            * (215.0 - 40.0)
            / (high - low)
            + 40.0
        )

        l_normalized = np.clip(
            l_normalized,
            0,
            255
        ).astype(np.uint8)

    else:

        l_normalized = l_channel

    # CLAHE contrast enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l_equalized = clahe.apply(l_normalized)

    # Merge LAB channels
    normalized_lab = cv2.merge(
        [l_equalized, a_channel, b_channel]
    )

    # Convert LAB back to RGB
    normalized_rgb = cv2.cvtColor(
        normalized_lab,
        cv2.COLOR_LAB2RGB
    )

    return Image.fromarray(normalized_rgb)


# ==========================================
# 6. EXTRACT IMAGE FEATURES
# ==========================================

def extract_features(image_path):

    try:

        image = Image.open(image_path).convert("RGB")

        # Apply lighting normalization
        image = normalize_lighting(image)

        # MobileNetV2 preprocessing
        image_tensor = preprocess(image)

        image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(device)

        with torch.no_grad():

            features = model(image_tensor)

        return features.cpu().numpy().flatten()

    except Exception as e:

        print("Image error:", image_path, e)

        return None


# ==========================================
# 7. PROCESS EACH SAMPLE
# ==========================================

def process_dataset(csv_file, output_file):

    df = pd.read_csv(csv_file)

    results = []

    for _, row in df.iterrows():

        sample_id = str(row["sample_id"])

        sample_folder = IMAGE_DIR / sample_id

        if not sample_folder.exists():

            print("Folder missing:", sample_id)

            continue

        image_files = []

        for ext in ["*.jpg", "*.jpeg", "*.png"]:

            image_files.extend(
                sample_folder.glob(ext)
            )

        if not image_files:

            print("No images found:", sample_id)

            continue

        image_features = []

        print(
            f"\nProcessing {sample_id} "
            f"({len(image_files)} images)"
        )

        for image_path in sorted(image_files):

            feature = extract_features(image_path)

            if feature is not None:

                image_features.append(feature)

        if not image_features:

            print("No valid features:", sample_id)

            continue

        # Average all image features of one sample
        average_features = np.mean(
            image_features,
            axis=0
        )

        result = {

            "sample_id": sample_id,

            "fruit": row["fruit"],

            "freshness": row["freshness"],

            "target": row["target"],

            "image_count": len(image_features)

        }

        # Save 1280 visual features
        for i, value in enumerate(average_features):

            result[f"image_feature_{i}"] = value

        results.append(result)

    output_df = pd.DataFrame(results)

    output_df.to_csv(
        output_file,
        index=False
    )

    print("\n================================")
    print("IMAGE FEATURE EXTRACTION DONE")
    print("================================")

    print("Total samples:", len(output_df))

    print("Feature dimensions:", 1280)

    print("Saved:", output_file)

    return output_df


# ==========================================
# 8. TRAIN IMAGE FEATURES
# ==========================================

print("\n========== TRAIN IMAGES ==========")

train_features = process_dataset(
    TRAIN_FILE,
    TRAIN_OUTPUT
)


# ==========================================
# 9. TEST IMAGE FEATURES
# ==========================================

print("\n========== TEST IMAGES ==========")

test_features = process_dataset(
    TEST_FILE,
    TEST_OUTPUT
)


print("\nALL IMAGE PROCESSING COMPLETED!")
