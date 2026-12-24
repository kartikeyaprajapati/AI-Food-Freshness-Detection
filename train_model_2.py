
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# 1. PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

TRAIN_FILE = DATASET_DIR / "train_fused_features.csv"
TEST_FILE = DATASET_DIR / "test_fused_features.csv"


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading fused datasets...")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))


# ==========================================
# 3. SELECT SENSOR AND IMAGE FEATURES
# ==========================================

sensor_columns = [
    "gas_change_pct",
    "late_slope_pct_per_reading",
    "humidity_change",
    "temperature_change",
    "gas_humidity_corr"
]

image_columns = [
    col for col in train_df.columns
    if col.startswith("image_feature_")
]

if not all(col in train_df.columns for col in sensor_columns):
    raise ValueError("Required sensor features missing!")

if not image_columns:
    raise ValueError("Image features not found!")

if set(sensor_columns).intersection(image_columns):
    raise ValueError("Sensor and image feature overlap!")

print("\nSensor features:", len(sensor_columns))
print("Image features:", len(image_columns))


# ==========================================
# 4. PREPARE DATA
# ==========================================

y_train = train_df["target"].astype(str).to_numpy()
y_test = test_df["target"].astype(str).to_numpy()

X_sensor_train = train_df[sensor_columns].copy()
X_sensor_test = test_df[sensor_columns].copy()

X_image_train = train_df[image_columns].copy()
X_image_test = test_df[image_columns].copy()

# Check image feature alignment
if list(X_image_train.columns) != [
    col for col in test_df.columns if col.startswith("image_feature_")
]:
    raise ValueError("Image feature columns mismatch!")

# Convert to numeric
X_sensor_train = X_sensor_train.apply(
    pd.to_numeric, errors="coerce"
)
X_sensor_test = X_sensor_test.apply(
    pd.to_numeric, errors="coerce"
)

X_image_train = X_image_train.apply(
    pd.to_numeric, errors="coerce"
)
X_image_test = X_image_test.apply(
    pd.to_numeric, errors="coerce"
)

# Replace invalid values
for data in [
    X_sensor_train,
    X_sensor_test,
    X_image_train,
    X_image_test
]:
    data.replace([np.inf, -np.inf], np.nan, inplace=True)

# Training-only median imputation
sensor_medians = X_sensor_train.median()
image_medians = X_image_train.median()

X_sensor_train = X_sensor_train.fillna(sensor_medians)
X_sensor_test = X_sensor_test.fillna(sensor_medians)

X_image_train = X_image_train.fillna(image_medians)
X_image_test = X_image_test.fillna(image_medians)

# Convert to NumPy
X_sensor_train = X_sensor_train.to_numpy(dtype=np.float32)
X_sensor_test = X_sensor_test.to_numpy(dtype=np.float32)

X_image_train = X_image_train.to_numpy(dtype=np.float32)
X_image_test = X_image_test.to_numpy(dtype=np.float32)


# ==========================================
# 5. TRAIN SENSOR MODEL
# ==========================================

print("\nTraining Sensor Random Forest...")

sensor_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

sensor_model.fit(X_sensor_train, y_train)

print("Sensor model trained!")


# ==========================================
# 6. TRAIN IMAGE MODEL
# ==========================================

print("\nTraining Image Random Forest...")

image_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

image_model.fit(X_image_train, y_train)

print("Image model trained!")



# ==========================================
# 7. GET CLASS PROBABILITIES
# ==========================================

print("\nGenerating predictions...")

sensor_prob = sensor_model.predict_proba(X_sensor_test)

image_prob = image_model.predict_proba(X_image_test)

classes = sensor_model.classes_

if not np.array_equal(classes, image_model.classes_):
    raise ValueError("Model class order mismatch!")

labels = sorted(set(y_train) | set(y_test))


# ==========================================
# 8. INDIVIDUAL MODEL PREDICTIONS
# ==========================================

sensor_predictions = classes[
    np.argmax(sensor_prob, axis=1)
]

image_predictions = classes[
    np.argmax(image_prob, axis=1)
]


# ==========================================
# 9. 50:50 PROBABILITY FUSION
# ==========================================

print("\nApplying 50:50 fusion...")

final_prob = (
    0.50 * sensor_prob +
    0.50 * image_prob
)

predictions = classes[
    np.argmax(final_prob, axis=1)
]


# ==========================================
# 10. EVALUATION FUNCTION
# ==========================================

def evaluate_model(name, y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    print("\n================================")
    print(name)
    print("================================")

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    print("Confusion Matrix:")
    print(cm)

    return cm


# ==========================================
# 11. EVALUATE ALL THREE MODELS
# ==========================================

sensor_cm = evaluate_model(
    "SENSOR ONLY MODEL",
    y_test,
    sensor_predictions
)

image_cm = evaluate_model(
    "IMAGE ONLY MODEL",
    y_test,
    image_predictions
)

fusion_cm = evaluate_model(
    "50:50 MULTIMODAL FUSION",
    y_test,
    predictions
)


# ==========================================
# 12. SAVE FUSION CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(10, 7))

sns.heatmap(
    fusion_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Model 2 - 50:50 Multimodal Fusion")

plt.tight_layout()

plt.savefig(
    MODEL_DIR / "model_2_confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nAll three model evaluations completed!")
