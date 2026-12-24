
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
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
# 2. LOAD FUSED DATA
# ==========================================

print("\nLoading fused datasets...")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))


# ==========================================
# 3. SELECT FEATURES
# ==========================================

exclude_columns = [
    "sample_id",
    "fruit",
    "freshness",
    "target",
    "reading_count",
    "image_count"
]

feature_columns = [
    col for col in train_df.columns
    if col not in exclude_columns
]

X_train = train_df[feature_columns].copy()
X_test = test_df[feature_columns].copy()

y_train = train_df["target"].astype(str).to_numpy()
y_test = test_df["target"].astype(str).to_numpy()

# Ensure identical feature columns
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Train and Test feature columns mismatch!")

# Convert all features to numeric
X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_test = X_test.apply(pd.to_numeric, errors="coerce")

# Replace infinite values
X_train = X_train.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

# Impute using training medians only
medians = X_train.median()

X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

# Convert to NumPy arrays
X_train = X_train.to_numpy(dtype=np.float32)
X_test = X_test.to_numpy(dtype=np.float32)

print("Total features:", X_train.shape[1])


# ==========================================
# 4. TRAIN RANDOM FOREST
# ==========================================

print("\nTraining Model 1...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed!")


# ==========================================
# 5. TEST PREDICTION
# ==========================================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL 1 RESULTS ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")

labels = sorted(set(y_train) | set(y_test))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0
    )
)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 6. GROUP FEATURE IMPORTANCE
# ==========================================

sensor_columns = [
    "gas_change_pct",
    "late_slope_pct_per_reading",
    "humidity_change",
    "temperature_change",
    "gas_humidity_corr"
]

image_columns = [
    col for col in feature_columns
    if col.startswith("image_feature_")
]

sensor_indices = [
    feature_columns.index(col)
    for col in sensor_columns
    if col in feature_columns
]

image_indices = [
    feature_columns.index(col)
    for col in image_columns
]

sensor_importance = model.feature_importances_[sensor_indices].sum()
image_importance = model.feature_importances_[image_indices].sum()

total_importance = sensor_importance + image_importance

print("\n========== MODALITY IMPORTANCE ==========")

if total_importance > 0:
    print(
        "Sensor importance:",
        round(sensor_importance / total_importance * 100, 2),
        "%"
    )

    print(
        "Image importance:",
        round(image_importance / total_importance * 100, 2),
        "%"
    )


# ==========================================
# 7. CROSS VALIDATION
# ==========================================

print("\n========== CROSS VALIDATION ==========")

class_counts = pd.Series(y_train).value_counts()

n_splits = min(4, int(class_counts.min()))

if n_splits >= 2:

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    cv_scores = cross_val_score(
        RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    print("CV scores:", np.round(cv_scores, 4))
    print("Mean CV accuracy:", round(cv_scores.mean() * 100, 2), "%")

else:
    print("Not enough samples for cross-validation.")


# ==========================================
# 8. SAVE MODEL
# ==========================================

print("\nSaving Model 1...")

joblib.dump(
    model,
    MODEL_DIR / "multimodal_model_1.joblib"
)

joblib.dump(
    medians,
    MODEL_DIR / "multimodal_medians_1.joblib"
)

joblib.dump(
    feature_columns,
    MODEL_DIR / "multimodal_columns_1.joblib"
)


# ==========================================
# 9. CONFUSION MATRIX GRAPH
# ==========================================

plt.figure(figsize=(10, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Model 1 - Multimodal Confusion Matrix")

plt.tight_layout()

plt.savefig(
    MODEL_DIR / "model_1_confusion_matrix.png",
    dpi=300
)

plt.close()


print("\n================================")
print("MODEL 1 SAVED SUCCESSFULLY!")
print("================================")

print("Saved files:")

for file in MODEL_DIR.iterdir():
    print(file.name)
