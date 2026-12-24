
from pathlib import Path
from datetime import datetime
import threading, time, csv
import cv2, serial, numpy as np, pandas as pd, joblib, torch
from PIL import Image
from torchvision import models

class FoodFreshEngine:
    def __init__(self, base_dir, com_port="COM13", baud_rate=115200, camera_index=1):
        self.base = Path(base_dir)
        self.model_dir = self.base / "models"
        self.readings = self.base / "readings"
        self.images = self.readings / "images"
        self.live = self.readings / "live_runs"
        self.images.mkdir(parents=True, exist_ok=True)
        self.live.mkdir(parents=True, exist_ok=True)
        self.com_port, self.baud_rate, self.camera_index = com_port, baud_rate, camera_index
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.serial_stop = threading.Event()
        self.sensor = {}
        self.frame = None
        self.worker = None
        self.state = dict(status="idle", food=None, duration=0, interval=0,
            elapsed=0.0, remaining=0.0, captures=0, target=0, message="Ready",
            sensor_connected=False, camera_connected=False, prediction=None,
            prediction_type=None, error=None, sample_id=None, csv_path=None, image_dir=None)

        self.model = joblib.load(self.model_dir / "multimodal_model_1.joblib")
        self.medians = joblib.load(self.model_dir / "multimodal_medians_1.joblib")
        self.columns = joblib.load(self.model_dir / "multimodal_columns_1.joblib")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.weights = models.MobileNet_V2_Weights.DEFAULT
        self.image_model = models.mobilenet_v2(weights=self.weights)
        self.image_model.classifier = torch.nn.Identity()
        self.image_model.to(self.device).eval()
        self.preprocess = self.weights.transforms()

    def snapshot(self):
        with self.lock:
            s = dict(self.state)
            s["sensor"] = dict(self.sensor)
            s["frame"] = None if self.frame is None else self.frame.copy()
            return s

    def start(self, food):
        if self.worker and self.worker.is_alive():
            raise RuntimeError("An experiment is already running.")
        food = food.upper()
        if food == "BANANA":
            interval, duration = 30, 300
        elif food == "JAM":
            interval, duration = 60, 900
        else:
            raise ValueError("Choose Banana or Jam.")
        self.stop_event.clear()
        self.serial_stop.clear()
        with self.lock:
            self.sensor = {}
            self.frame = None
            self.state.update(status="starting", food=food.title(), duration=duration,
                interval=interval, elapsed=0.0, remaining=float(duration),
                captures=0, target=duration // interval, message="Starting hardware...",
                sensor_connected=False, camera_connected=False, prediction=None,
                prediction_type=None, error=None, sample_id=None, csv_path=None, image_dir=None)
        threading.Thread(target=self._serial_reader, daemon=True).start()
        self.worker = threading.Thread(target=self._run, args=(food, interval, duration), daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        with self.lock:
            self.state["message"] = "Stopping. No final prediction will be generated if stopped early."

    def _serial_reader(self):
        try:
            with serial.Serial(self.com_port, self.baud_rate, timeout=1) as esp:
                with self.lock:
                    self.state["sensor_connected"] = True
                time.sleep(2)
                esp.reset_input_buffer()
                while not self.serial_stop.is_set() and not self.stop_event.is_set():
                    line = esp.readline().decode("utf-8", errors="ignore").strip()
                    if not line.startswith("DATA,"):
                        continue
                    p = line.split(",")
                    if len(p) != 6:
                        continue
                    try:
                        _, millis, temp, hum, pressure, gas = p
                        reading = dict(temperature_c=float(temp), humidity_percent=float(hum),
                            pressure_hpa=float(pressure), gas_resistance_kohm=float(gas),
                            sensor_timestamp=datetime.now().isoformat(timespec="milliseconds"),
                            esp32_millis=millis)
                        with self.lock:
                            self.sensor.update(reading)
                    except ValueError:
                        pass
        except Exception as e:
            with self.lock:
                self.state["error"] = f"ESP32/COM port error: {e}"
                self.state["message"] = "ESP32 connection failed. Check COM13 and close Arduino Serial Monitor."

    @staticmethod
    def normalize_lighting(image):
        arr = np.array(image.convert("RGB"))
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        low, high = np.percentile(l, 5), np.percentile(l, 95)
        if high > low:
            l = np.clip((l.astype(np.float32)-low)*175.0/(high-low)+40.0, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab2 = cv2.merge([clahe.apply(l), a, b])
        return Image.fromarray(cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB))

    def _image_feature(self, path):
        im = self.normalize_lighting(Image.open(path).convert("RGB"))
        x = self.preprocess(im).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.image_model(x).cpu().numpy().flatten()

    @staticmethod
    def _sensor_features(rows):
        df = pd.DataFrame(rows)
        df["sensor_timestamp"] = pd.to_datetime(df["sensor_timestamp"], errors="coerce")
        df = df.sort_values("sensor_timestamp")
        gas = df.gas_resistance_kohm.to_numpy(float)
        hum = df.humidity_percent.to_numpy(float)
        temp = df.temperature_c.to_numpy(float)
        n = len(df)
        if n < 4 or gas[0] == 0:
            return None
        change = (np.mean(gas[-3:]) - gas[0]) / gas[0] * 100
        late = ((gas[n//3:] - gas[0]) / gas[0]) * 100
        slope = np.polyfit(np.arange(len(late)), late, 1)[0]
        corr = 0.0 if np.std(gas) == 0 or np.std(hum) == 0 else np.corrcoef(gas, hum)[0, 1]
        if not np.isfinite(corr):
            corr = 0.0
        return dict(gas_change_pct=change, late_slope_pct_per_reading=slope,
            humidity_change=hum[-1]-hum[0], temperature_change=temp[-1]-temp[0],
            gas_humidity_corr=corr)

    def _predict(self, sensor_features, image_features, fruit):
        img = np.asarray(image_features, dtype=np.float32)
        if img.size != 1280:
            raise ValueError(f"Expected 1280 image features, got {img.size}")
        combined = {**sensor_features, **{f"image_feature_{i}": v for i, v in enumerate(img)}}
        X = pd.DataFrame([combined]).reindex(columns=self.columns)
        X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        X = X.fillna(self.medians).to_numpy(dtype=np.float32)
        probs = self.model.predict_proba(X)[0]
        classes = self.model.classes_
        idx = [i for i, c in enumerate(classes) if str(c).startswith(fruit + "_")]
        if not idx:
            raise ValueError(f"No {fruit} classes found in Model 1.")
        total = float(sum(probs[i] for i in idx))
        best = max(idx, key=lambda i: probs[i])
        class_probs = {str(classes[i]).split("_", 1)[1]:
            (float(probs[i] / total * 100) if total else 0.0) for i in idx}
        return dict(prediction=str(classes[best]), confidence=float(probs[best]*100),
            fruit_confidence=float(probs[best]/total*100) if total else 0.0,
            class_probabilities=class_probs)

    def _run(self, fruit, interval, duration):
        sample = fruit + "_LIVE_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        img_dir = self.images / sample
        img_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.live / f"{sample}.csv"
        with self.lock:
            self.state.update(sample_id=sample, csv_path=str(csv_path), image_dir=str(img_dir))
        camera = None
        rows, img_features = [], []
        try:
            camera = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not camera.isOpened():
                camera.release()
                camera = cv2.VideoCapture(self.camera_index)
            if not camera.isOpened():
                raise RuntimeError(f"Camera index {self.camera_index} could not be opened.")
            with self.lock:
                self.state.update(status="running", camera_connected=True, message="Experiment running")
            fields = ["capture_timestamp","sample_id","image_path","temperature_c","humidity_percent",
                "pressure_hpa","gas_resistance_kohm","sensor_timestamp"]
            start, next_capture = time.monotonic(), time.monotonic()
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                while not self.stop_event.is_set():
                    ok, frame = camera.read()
                    if not ok:
                        raise RuntimeError("Camera frame could not be read.")
                    elapsed = time.monotonic() - start
                    with self.lock:
                        self.frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        self.state.update(elapsed=min(elapsed,duration), remaining=max(0,duration-elapsed))
                    if elapsed >= duration:
                        break
                    if time.monotonic() >= next_capture:
                        with self.lock:
                            sensor = dict(self.sensor)
                        if not sensor:
                            with self.lock:
                                self.state["message"] = "Waiting for ESP32 sensor data..."
                            time.sleep(.15)
                            continue
                        now = datetime.now()
                        path = img_dir / f"{sample}_{now.strftime('%Y%m%d_%H%M%S')}.jpg"
                        if cv2.imwrite(str(path), frame):
                            feat = self._image_feature(path)
                            img_features.append(feat)
                            row = dict(capture_timestamp=now.isoformat(timespec="milliseconds"),
                                sample_id=sample, image_path=str(path), temperature_c=sensor["temperature_c"],
                                humidity_percent=sensor["humidity_percent"], pressure_hpa=sensor["pressure_hpa"],
                                gas_resistance_kohm=sensor["gas_resistance_kohm"],
                                sensor_timestamp=sensor["sensor_timestamp"])
                            writer.writerow(row); f.flush(); rows.append(sensor)
                            with self.lock:
                                self.state.update(captures=len(rows), message=f"Capture {len(rows)} saved")
                            sf = self._sensor_features(rows)
                            if sf is not None:
                                pred = self._predict(sf, np.mean(np.array(img_features), axis=0), fruit)
                                with self.lock:
                                    self.state.update(prediction=pred, prediction_type="Provisional")
                        next_capture = time.monotonic() + interval
                    time.sleep(.03)
            completed = not self.stop_event.is_set() and time.monotonic()-start >= duration
            if not completed:
                with self.lock:
                    self.state.update(status="stopped", message="Stopped early; final prediction not generated.")
                return
            sf = self._sensor_features(rows)
            if sf is None or not img_features:
                raise RuntimeError("Insufficient valid data for final prediction.")
            result = self._predict(sf, np.mean(np.array(img_features), axis=0), fruit)
            with self.lock:
                self.state.update(status="completed", prediction=result, prediction_type="Final",
                    elapsed=float(duration), remaining=0.0, message="Final Model 1 prediction ready.")
        except Exception as e:
            with self.lock:
                self.state.update(status="error", error=str(e), message="Experiment failed.")
        finally:
            self.serial_stop.set()
            if camera is not None:
                camera.release()
