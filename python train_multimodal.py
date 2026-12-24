
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# =====================================
# 1. PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

TRAIN_FILE = DATASET_DIR / "train_fused_features.csv"
TEST_FILE = DATASET_DIR / "test_fused_features.csv"

# =====================================
# 2. LOAD DATA
# =====================================

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Train samples:", len(train_df))
print("Test samples:", len(test_df))

# =====================================
# 3. PREPARE FEATURES
# =====================================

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

y_train = train_df["target"]
y_test = test_df["target"]

# Check feature alignment
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Train and Test features do not match!")

# Replace invalid values
X_train = X_train.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

# Impute using training data only
medians = X_train.median()

X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

# =====================================
# 4. FEATURE SCALING
# =====================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================
# 5. TRAIN MODEL
# =====================================

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_scaled, y_train)

print("Training completed!")

# =====================================
# 6. PREDICTION
# =====================================

y_pred = model.predict(X_test_scaled)

# =====================================
# 7. EVALUATION
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

labels = sorted(
    set(y_train) | set(y_test)
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\nConfusion Matrix:")
print(cm)

# =====================================
# 8. SAVE MODEL
# =====================================

joblib.dump(
    model,
    MODEL_DIR / "multimodal_model_1.joblib"
)

joblib.dump(
    scaler,
    MODEL_DIR / "multimodal_scaler_1.joblib"
)

joblib.dump(
    medians,
    MODEL_DIR / "multimodal_medians_1.joblib"
)

joblib.dump(
    feature_columns,
    MODEL_DIR / "multimodal_columns_1.joblib"
)

# =====================================
# 9. CONFUSION MATRIX GRAPH
# =====================================

plt.figure(figsize=(10, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=labels,
    yticklabels=labels,
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.title("Model 1 - Multimodal Confusion Matrix")

plt.tight_layout()

plt.savefig(
    MODEL_DIR / "model_1_confusion_matrix.png"
)

plt.show()

print("\nModel 1 saved successfully!")