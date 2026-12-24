from pathlib import Path
from datetime import datetime
import threading
import time
import csv

import cv2
import serial
import numpy as np
import pandas as pd
import joblib
import torch

from PIL import Image
from torchvision import models


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
READINGS_DIR = BASE_DIR / "readings"
IMAGE_DIR = READINGS_DIR / "images"
LIVE_DIR = READINGS_DIR / "live_runs"

COM_PORT = "COM13"
BAUD_RATE = 115200
CAMERA_INDEX = 1

LIVE_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD UPDATED MODEL 1 ONLY
# ==========================================

print("\nLoading updated Model 1...")

model_1 = joblib.load(
    MODEL_DIR / "multimodal_model_1.joblib"
)

medians_1 = joblib.load(
    MODEL_DIR / "multimodal_medians_1.joblib"
)

columns_1 = joblib.load(
    MODEL_DIR / "multimodal_columns_1.joblib"
)

print("Updated Model 1 loaded successfully!")
print("Model features:", len(columns_1))
print("Model classes:", list(model_1.classes_))


# ==========================================
# 3. LOAD MOBILENETV2 FEATURE EXTRACTOR
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Image processing device:", device)

weights = models.MobileNet_V2_Weights.DEFAULT

image_model = models.mobilenet_v2(weights=weights)

# Remove classification layer, same as training
image_model.classifier = torch.nn.Identity()

image_model = image_model.to(device)
image_model.eval()

preprocess = weights.transforms()

print("MobileNetV2 loaded!")


# ==========================================
# 4. LIGHTING NORMALIZATION
# Must match extract_image_features.py
# ==========================================

def normalize_lighting(image):

    image_np = np.array(image.convert("RGB"))

    # RGB to LAB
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

    normalized_lab = cv2.merge(
        [l_equalized, a_channel, b_channel]
    )

    normalized_rgb = cv2.cvtColor(
        normalized_lab,
        cv2.COLOR_LAB2RGB
    )

    return Image.fromarray(normalized_rgb)


# ==========================================
# 5. SENSOR DATA READER
# ==========================================

latest_sensor = {}
sensor_lock = threading.Lock()
stop_event = threading.Event()


def read_sensor():

    try:

        with serial.Serial(
            COM_PORT,
            BAUD_RATE,
            timeout=2
        ) as esp:

            print("\nESP32 connected!")

            time.sleep(2)
            esp.reset_input_buffer()

            while not stop_event.is_set():

                line = esp.readline().decode(
                    "utf-8",
                    errors="ignore"
                ).strip()

                if not line.startswith("DATA,"):
                    continue

                parts = line.split(",")

                if len(parts) != 6:
                    continue

                try:

                    _, millis, temp, humidity, pressure, gas = parts

                    reading = {
                        "temperature_c": float(temp),
                        "humidity_percent": float(humidity),
                        "pressure_hpa": float(pressure),
                        "gas_resistance_kohm": float(gas),
                        "sensor_timestamp": datetime.now().isoformat(
                            timespec="milliseconds"
                        ),
                        "esp32_millis": millis
                    }

                    with sensor_lock:
                        latest_sensor.update(reading)

                except ValueError:
                    continue

    except serial.SerialException as error:
        print("\nESP32/COM port error:", error)

    except Exception as error:
        print("\nSensor reader error:", error)


# ==========================================
# 6. EXTRACT ONE NORMALIZED IMAGE FEATURE
# ==========================================

def extract_image_feature(image_path):

    try:

        image = Image.open(image_path).convert("RGB")

        # Same normalization used during feature extraction
        image = normalize_lighting(image)

        # Same MobileNetV2 preprocessing
        tensor = preprocess(image).unsqueeze(0).to(device)

        with torch.no_grad():
            features = image_model(tensor)

        return features.cpu().numpy().flatten()

    except Exception as error:

        print("Image feature error:", image_path, error)
        return None


# ==========================================
# 7. CALCULATE SENSOR FEATURES
# Same logic as training feature extraction
# ==========================================

def calculate_sensor_features(readings):

    df = pd.DataFrame(readings)

    df["sensor_timestamp"] = pd.to_datetime(
        df["sensor_timestamp"],
        errors="coerce"
    )

    df = df.sort_values("sensor_timestamp")

    gas = df["gas_resistance_kohm"].to_numpy(dtype=float)
    humidity = df["humidity_percent"].to_numpy(dtype=float)
    temperature = df["temperature_c"].to_numpy(dtype=float)

    n = len(df)

    if n < 4:
        return None

    baseline = gas[0]

    if baseline == 0:
        return None

    gas_change_pct = (
        (np.mean(gas[-3:]) - baseline) / baseline
    ) * 100

    start_index = n // 3
    late_gas = gas[start_index:]

    gas_percent = (
        (late_gas - baseline) / baseline
    ) * 100

    x = np.arange(len(gas_percent))

    late_slope = np.polyfit(
        x,
        gas_percent,
        1
    )[0]

    humidity_change = humidity[-1] - humidity[0]
    temperature_change = temperature[-1] - temperature[0]

    if np.std(gas) == 0 or np.std(humidity) == 0:
        correlation = 0.0
    else:
        correlation = np.corrcoef(gas, humidity)[0, 1]

    if not np.isfinite(correlation):
        correlation = 0.0

    return {
        "gas_change_pct": gas_change_pct,
        "late_slope_pct_per_reading": late_slope,
        "humidity_change": humidity_change,
        "temperature_change": temperature_change,
        "gas_humidity_corr": correlation
    }


# ==========================================
# 8. AVERAGE IMAGE FEATURES
# ==========================================

def calculate_image_features(image_features):

    if not image_features:
        return None

    return np.mean(
        np.array(image_features),
        axis=0
    )


# ==========================================
# 9. PREDICT USING UPDATED MODEL 1 ONLY
# ==========================================

def predict_model_1(sensor_features, image_features, selected_fruit):

    image_array = np.asarray(
        image_features,
        dtype=np.float32
    )

    if image_array.size != 1280:
        raise ValueError(
            f"Expected 1280 image features, got {image_array.size}"
        )

    image_data = {
        f"image_feature_{i}": value
        for i, value in enumerate(image_array)
    }

    combined = {
        **sensor_features,
        **image_data
    }

    X = pd.DataFrame([combined])

    # Match exact training feature order
    X = X.reindex(columns=columns_1)

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(medians_1)

    X = X.to_numpy(dtype=np.float32)

    probabilities = model_1.predict_proba(X)[0]
    classes = model_1.classes_

    # Restrict output to the selected food type
    selected_indices = [
        i for i, class_name in enumerate(classes)
        if str(class_name).startswith(selected_fruit + "_")
    ]

    if not selected_indices:
        raise ValueError(
            f"No {selected_fruit} classes found in Model 1"
        )

    best_index = max(
        selected_indices,
        key=lambda i: probabilities[i]
    )

    selected_fruit_total = sum(
        probabilities[i] for i in selected_indices
    )

    result = {
        "prediction": str(classes[best_index]),
        "confidence": float(probabilities[best_index] * 100),
        "fruit_confidence": (
            float(
                probabilities[best_index]
                / selected_fruit_total * 100
            )
            if selected_fruit_total > 0
            else 0.0
        )
    }

    return result


# ==========================================
# 10. DISPLAY MODEL 1 PREDICTION
# ==========================================

def display_prediction(result, title):

    print("\n" + "=" * 45)
    print(title)
    print("=" * 45)

    print("\nMODEL 1 - MULTIMODAL")

    print("Prediction:", result["prediction"])

    print(
        "Original probability:",
        round(result["confidence"], 2),
        "%"
    )

    print(
        "Confidence within selected fruit:",
        round(result["fruit_confidence"], 2),
        "%"
    )

    print("=" * 45)


# ==========================================
# 11. MAIN COLLECTION FUNCTION
# ==========================================

def main():

    print("\nSelect food:")
    print("1. Banana")
    print("2. Jam")

    choice = input("\nEnter choice (1/2): ").strip()

    if choice == "1":
        fruit = "BANANA"
        interval = 30
        duration = 300

    elif choice == "2":
        fruit = "JAM"
        interval = 60
        duration = 900

    else:
        print("Invalid choice!")
        return

    sample_id = (
        fruit + "_LIVE_" +
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    sample_image_dir = IMAGE_DIR / sample_id
    sample_image_dir.mkdir(parents=True, exist_ok=True)

    csv_path = LIVE_DIR / f"{sample_id}.csv"

    csv_columns = [
        "capture_timestamp",
        "sample_id",
        "image_path",
        "temperature_c",
        "humidity_percent",
        "pressure_hpa",
        "gas_resistance_kohm",
        "sensor_timestamp"
    ]

    readings = []
    image_features = []

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("Camera open nahi hua. CAMERA_INDEX check karo.")
        return

    print("\nStarting collection:", sample_id)
    print("Duration:", duration // 60, "minutes")
    print("Capture interval:", interval, "seconds")
    print("Press Q to stop early.")

    start_time = time.monotonic()
    next_capture = start_time
    capture_count = 0

    try:

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=csv_columns
            )

            writer.writeheader()

            while not stop_event.is_set():

                success, frame = camera.read()

                if not success:
                    print("Camera frame nahi mila.")
                    break

                elapsed = time.monotonic() - start_time
                remaining = max(0, duration - elapsed)

                # Display overlay on a copy only.
                # Save the untouched original frame for ML.
                display_frame = frame.copy()

                cv2.putText(
                    display_frame,
                    f"{fruit} | {remaining:.0f}s remaining",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.imshow(
                    "Live Food Freshness",
                    display_frame
                )

                if elapsed >= duration:
                    break

                if time.monotonic() >= next_capture:

                    with sensor_lock:
                        sensor = latest_sensor.copy()

                    if not sensor:
                        print("Waiting for ESP32 sensor data...")
                        next_capture = time.monotonic() + 2
                        continue

                    capture_time = datetime.now()

                    image_name = (
                        sample_id + "_" +
                        capture_time.strftime("%Y%m%d_%H%M%S") +
                        ".jpg"
                    )

                    image_path = sample_image_dir / image_name

                    # Save original frame, without display text
                    saved = cv2.imwrite(
                        str(image_path),
                        frame
                    )

                    if saved:

                        feature = extract_image_feature(image_path)

                        if feature is not None:

                            capture_count += 1
                            image_features.append(feature)

                            row = {
                                "capture_timestamp": capture_time.isoformat(
                                    timespec="milliseconds"
                                ),
                                "sample_id": sample_id,
                                "image_path": str(image_path),
                                "temperature_c": sensor["temperature_c"],
                                "humidity_percent": sensor["humidity_percent"],
                                "pressure_hpa": sensor["pressure_hpa"],
                                "gas_resistance_kohm": sensor["gas_resistance_kohm"],
                                "sensor_timestamp": sensor["sensor_timestamp"]
                            }

                            writer.writerow(row)
                            file.flush()

                            readings.append(sensor.copy())

                            print(
                                f"\nCapture {capture_count} saved | "
                                f"Gas: {sensor['gas_resistance_kohm']} kOhm"
                            )

                            # Provisional prediction after 4 captures
                            sensor_features = calculate_sensor_features(
                                readings
                            )

                            image_average = calculate_image_features(
                                image_features
                            )

                            if (
                                sensor_features is not None
                                and image_average is not None
                            ):

                                result = predict_model_1(
                                    sensor_features,
                                    image_average,
                                    fruit
                                )

                                display_prediction(
                                    result,
                                    "PROVISIONAL PREDICTION - EXPERIMENTAL"
                                )

                    next_capture = time.monotonic() + interval

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\nCollection stopped manually.")
                    break

        print("\nCollection window finished.")

        # Final prediction only after full duration
        completed = (
            time.monotonic() - start_time >= duration
        )

        if not completed:
            print("Full collection duration complete nahi hui.")
            print("Final prediction nahi diya jayega.")
            return

        sensor_features = calculate_sensor_features(readings)
        image_average = calculate_image_features(image_features)

        if (
            sensor_features is None
            or image_average is None
        ):
            print("Insufficient valid data for final prediction.")
            return

        result = predict_model_1(
            sensor_features,
            image_average,
            fruit
        )

        display_prediction(
            result,
            "FINAL PREDICTION - MODEL 1"
        )

        print("\nSaved images:", sample_image_dir)
        print("Saved CSV:", csv_path)

    finally:
        camera.release()
        cv2.destroyAllWindows()


# ==========================================
# 12. START PROGRAM
# ==========================================

if __name__ == "__main__":

    sensor_thread = threading.Thread(
        target=read_sensor,
        daemon=True
    )

    sensor_thread.start()

    try:
        main()

    except KeyboardInterrupt:
        print("\nProgram interrupted.")

    finally:
        stop_event.set()

    print("\nLive engine closed.")
