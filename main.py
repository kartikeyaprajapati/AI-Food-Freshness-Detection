import cv2
import serial
import csv
import os
import time
import threading
from datetime import datetime

# ========== SETTINGS ==========
COM_PORT = "COM13"
BAUD_RATE = 115200
CAMERA_INDEX = 1

SAMPLE_ID = "JAM_F_BOX_0010"  # Change this for each experiment
PHOTO_INTERVAL_SECONDS = 60
COLLECTION_DURATION_SECONDS = 900  # 15 minutes

# ========== FOLDERS ==========
IMAGE_FOLDER = os.path.join("images", SAMPLE_ID)
os.makedirs(IMAGE_FOLDER, exist_ok=True)

CSV_FILE = "experiment_log_covered_box.csv"

# ========== SHARED SENSOR DATA ==========
latest_sensor = {
    "temperature_c": "",
    "humidity_percent": "",
    "pressure_hpa": "",
    "gas_resistance_kohm": "",
    "sensor_timestamp": ""
}

sensor_lock = threading.Lock()
stop_event = threading.Event()


# ========== CSV INITIALIZATION ==========
if not os.path.exists(CSV_FILE) or os.path.getsize(CSV_FILE) == 0:
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "capture_timestamp",
            "sample_id",
            "image_path",
            "temperature_c",
            "humidity_percent",
            "pressure_hpa",
            "gas_resistance_kohm",
            "sensor_timestamp"
        ])


# ========== SENSOR READER ==========
def read_sensor():
    try:
        with serial.Serial(COM_PORT, BAUD_RATE, timeout=2) as esp:
            print("ESP32 connected. Waiting for sensor data...")

            time.sleep(2)
            esp.reset_input_buffer()

            while not stop_event.is_set():
                line = esp.readline().decode(
                    "utf-8", errors="ignore"
                ).strip()

                if not line.startswith("DATA,"):
                    continue

                parts = line.split(",")

                if len(parts) != 6:
                    continue

                _, millis, temp, humidity, pressure, gas = parts

                with sensor_lock:
                    latest_sensor.update({
                        "temperature_c": temp,
                        "humidity_percent": humidity,
                        "pressure_hpa": pressure,
                        "gas_resistance_kohm": gas,
                        "sensor_timestamp": datetime.now().isoformat(
                            timespec="milliseconds"
                        )
                    })

                print(
                    f"Temp: {temp} C | "
                    f"Humidity: {humidity}% | "
                    f"Pressure: {pressure} hPa | "
                    f"Gas: {gas} kOhm"
                )

    except serial.SerialException as error:
        print("ESP32/COM port error:", error)
        print("Check COM port and close Arduino Serial Monitor.")

    except Exception as error:
        print("Sensor error:", error)


# ========== CAMERA AND DATA COLLECTION ==========
def main():
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("Camera open nahi hua. CAMERA_INDEX 0 ya 1 try karo.")
        stop_event.set()
        return

    

    print("\nFood Freshness Data Collection Started!")
    print(f"Sample ID: {SAMPLE_ID}")
    print("Photo interval: 60 seconds")
    print("Duration: 15 minutes")
    print("Q dabakar manually bhi stop kar sakte ho.\n")

    start_time = time.monotonic()
    next_capture = start_time
    photo_count = 0

    try:
        while not stop_event.is_set():

            elapsed = time.monotonic() - start_time

            # Automatically stop after 5 minutes
            if elapsed >= COLLECTION_DURATION_SECONDS:
                print("\n5 minutes complete! Data collection stopped.")
                break

            success, frame = camera.read()

            if not success:
                print("Camera se frame nahi mila.")
                break

            cv2.imshow("Food Freshness Camera", frame)

            now = time.monotonic()

            if now >= next_capture:
                capture_time = datetime.now()
                timestamp = capture_time.strftime("%Y%m%d_%H%M%S_%f")

                image_name = f"{SAMPLE_ID}_{timestamp}.jpg"
                image_path = os.path.join(IMAGE_FOLDER, image_name)

                saved = cv2.imwrite(image_path, frame)

                if saved:
                    with sensor_lock:
                        sensor = latest_sensor.copy()

                    if sensor["sensor_timestamp"]:
                        with open(
                            CSV_FILE, "a", newline="", encoding="utf-8"
                        ) as file:
                            writer = csv.writer(file)
                            writer.writerow([
                                capture_time.isoformat(timespec="milliseconds"),
                                SAMPLE_ID,
                                image_path,
                                sensor["temperature_c"],
                                sensor["humidity_percent"],
                                sensor["pressure_hpa"],
                                sensor["gas_resistance_kohm"],
                                sensor["sensor_timestamp"]
                            ])

                        photo_count += 1
                        print(f"\nPhoto {photo_count} saved: {image_path}")
                        print("Image + sensor data saved in:", CSV_FILE)

                    else:
                        print(
                            "Photo saved, lekin sensor reading abhi nahi mili."
                        )

                next_capture = time.monotonic() + PHOTO_INTERVAL_SECONDS

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\nCollection manually stopped.")
                break

    finally:
        stop_event.set()
        camera.release()
        cv2.destroyAllWindows()
        print(f"\nTotal photos saved with sensor data: {photo_count}")


if __name__ == "__main__":
    sensor_thread = threading.Thread(
        target=read_sensor,
        daemon=True
    )
    sensor_thread.start()

    main()

    print("Data collection finished.")
