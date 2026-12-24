
from pathlib import Path
import pandas as pd
import numpy as np

# =====================================
# 1. PROJECT PATH
# =====================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

TRAIN_FILE = DATASET_DIR / "train_data.csv"
TEST_FILE = DATASET_DIR / "test_data.csv"

OUTPUT_TRAIN = DATASET_DIR / "train_sensor_features.csv"
OUTPUT_TEST = DATASET_DIR / "test_sensor_features.csv"


# =====================================
# 2. SENSOR FEATURE EXTRACTION
# =====================================

def extract_features(df):

    required_columns = [
        "sample_id",
        "fruit",
        "freshness",
        "sensor_timestamp",
        "gas_resistance_kohm",
        "humidity_percent",
        "temperature_c"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df = df.copy()

    # Convert sensor values to numeric
    numeric_columns = [
        "gas_resistance_kohm",
        "humidity_percent",
        "temperature_c"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["sensor_timestamp"] = pd.to_datetime(
        df["sensor_timestamp"],
        errors="coerce"
    )

    # Remove invalid sensor rows
    df = df.dropna(
        subset=[
            "sample_id",
            "gas_resistance_kohm",
            "humidity_percent",
            "temperature_c"
        ]
    )

    results = []

    # One output row per sample
    for sample_id, group in df.groupby("sample_id"):

        # Sort readings by timestamp
        group = group.sort_values("sensor_timestamp")

        gas = group["gas_resistance_kohm"].to_numpy()
        humidity = group["humidity_percent"].to_numpy()
        temperature = group["temperature_c"].to_numpy()

        n = len(group)

        if n < 4:
            print(f"Skipping {sample_id}: insufficient readings")
            continue

        # =================================
        # BASELINE = FIRST READING
        # =================================

        gas_baseline = gas[0]
        humidity_baseline = humidity[0]
        temperature_baseline = temperature[0]

        if gas_baseline == 0:
            print(f"Skipping {sample_id}: zero gas baseline")
            continue

        # =================================
        # FEATURE 1: GAS CHANGE %
        # Average of last 3 readings
        # =================================

        last_gas_average = np.mean(gas[-3:])

        gas_change_pct = (
            (last_gas_average - gas_baseline)
            / gas_baseline
        ) * 100

        # =================================
        # FEATURE 2: LATE GAS SLOPE
        # Start after first one-third
        # =================================

        start_index = n // 3

        late_gas = gas[start_index:]

        gas_percent = (
            (late_gas - gas_baseline)
            / gas_baseline
        ) * 100

        x = np.arange(len(gas_percent))

        late_slope = np.polyfit(
            x,
            gas_percent,
            1
        )[0]

        # =================================
        # FEATURE 3: HUMIDITY CHANGE
        # =================================

        humidity_change = (
            humidity[-1] - humidity_baseline
        )

        # =================================
        # FEATURE 4: TEMPERATURE CHANGE
        # =================================

        temperature_change = (
            temperature[-1] - temperature_baseline
        )

        # =================================
        # FEATURE 5: GAS-HUMIDITY CORRELATION
        # =================================

        if np.std(gas) == 0 or np.std(humidity) == 0:
            gas_humidity_corr = 0.0
        else:
            gas_humidity_corr = np.corrcoef(
                gas,
                humidity
            )[0, 1]

        if not np.isfinite(gas_humidity_corr):
            gas_humidity_corr = 0.0

        # =================================
        # SAVE SAMPLE FEATURES
        # =================================

        results.append({

            "sample_id": sample_id,

            "fruit": group["fruit"].iloc[0],

            "freshness": group["freshness"].iloc[0],

            "target": (
                str(group["fruit"].iloc[0])
                + "_"
                + str(group["freshness"].iloc[0])
            ),

            "reading_count": n,

            "gas_change_pct": gas_change_pct,

            "late_slope_pct_per_reading": late_slope,

            "humidity_change": humidity_change,

            "temperature_change": temperature_change,

            "gas_humidity_corr": gas_humidity_corr

        })

    return pd.DataFrame(results)


# =====================================
# 3. PROCESS TRAIN DATA
# =====================================

print("\n========== SENSOR FEATURE EXTRACTION ==========")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("\nProcessing training data...")

train_features = extract_features(train_df)

print("Training samples:", len(train_features))

train_features.to_csv(
    OUTPUT_TRAIN,
    index=False
)


# =====================================
# 4. PROCESS TEST DATA
# =====================================

print("\nProcessing testing data...")

test_features = extract_features(test_df)

print("Testing samples:", len(test_features))

test_features.to_csv(
    OUTPUT_TEST,
    index=False
)


# =====================================
# 5. FINAL REPORT
# =====================================

print("\n========== TRAIN FEATURES ==========")
print(train_features.head())

print("\n========== TEST FEATURES ==========")
print(test_features.head())

print("\n========== FEATURE EXTRACTION DONE ==========")

print("\nSaved files:")
print(OUTPUT_TRAIN)
print(OUTPUT_TEST)
