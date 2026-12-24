"""
Multimodal food-spoilage model: image features + baseline-normalised sensor features.

Key differences from the earlier script:
 1. Split is by RUN (sample_id), never by single reading -> no leakage.
 2. Sensor features are computed PER RUN against that run's own first reading
    (gas change %, late slope, humidity change, gas-humidity correlation, ...).
 3. Pressure is NOT used (it identifies day/time, not spoilage).
 4. Two separate models (image, sensor) whose probabilities are fused.
 5. Label comes from the sample_id (..._F_... / _M_... / _S_...), one row per run.

Expected input: one CSV with the columns you already have:
 capture_timestamp, sample_id, image_path, temperature_c, humidity_percent,
 pressure_hpa, gas_resistance_kohm, sensor_timestamp
"""
from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import torch
import torchvision.transforms as transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = Path(r"C:\Users\mahakaal\OneDrive\Desktop\food_freshness_project\readings\experiment_log_covered_box.csv")
IMAGE_ROOT = Path(r"C:\Users\mahakaal\OneDrive\Desktop\food_freshness_project\readings")   # folder that contains "images\..."
SEED = 42

# ---------------------------------------------------------------- labels
def label_from_id(sample_id):
    m = re.search(r"_(F|M|S)_BOX", sample_id)
    return m.group(1) if m else None

df = pd.read_csv(CSV_PATH)
df["label"] = df["sample_id"].apply(label_from_id)
df = df[df["label"].notna()].copy()
# drop stray rows recorded in a different context (Oct 26 rows)
df = df[~df["capture_timestamp"].str.startswith("2026-10-26")].copy()
df["food"] = np.where(df["sample_id"].str.startswith("JAM"), "jam", "banana")
df = df.sort_values(["sample_id", "capture_timestamp"]).reset_index(drop=True)

# ---------------------------------------------------------------- sensor features (per run, vs baseline)
def run_sensor_features(g):
    g = g.sort_values("capture_timestamp")
    gas = g["gas_resistance_kohm"].to_numpy(float)
    hum = g["humidity_percent"].to_numpy(float)
    n = len(gas)
    x = np.arange(n)
    k = max(n // 3, 1)                       # skip the closing transient
    late_slope = np.polyfit(x[k:], gas[k:], 1)[0] / gas[k:].mean() * 100 if n - k >= 3 else 0.0
    corr = np.corrcoef(gas, hum)[0, 1] if n > 3 else 0.0
    return pd.Series({
        "gas_change_pct": 100 * (gas[-3:].mean() - gas[0]) / gas[0],
        "gas_min_change_pct": 100 * (gas.min() - gas[0]) / gas[0],
        "gas_late_slope_pct": late_slope,
        "hum_change": hum[-3:].mean() - hum[0],
        "gas_hum_corr": 0.0 if np.isnan(corr) else corr,
        "gas_noise_pct": 100 * np.std(np.diff(gas)) / gas.mean(),
    })
# NOTE: temperature and pressure are deliberately left out (handling heat / day effects).

runs = df.groupby("sample_id").apply(run_sensor_features)
meta = df.groupby("sample_id").agg(label=("label", "first"), food=("food", "first"))
runs = runs.join(meta)
sensor_cols = [c for c in runs.columns if c not in ("label", "food")]

# ---------------------------------------------------------------- image features (per run = mean over its frames)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
backbone.classifier = torch.nn.Identity()            # 1280-d embedding instead of 1000 logits
backbone = backbone.to(device).eval()
preprocess = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def resolve(p):
    return IMAGE_ROOT / Path(str(p).replace("\\", "/"))

def image_embedding(paths):
    embs = []
    for p in paths:
        try:
            img = Image.open(resolve(p)).convert("RGB")
            with torch.no_grad():
                embs.append(backbone(preprocess(img).unsqueeze(0).to(device)).squeeze().cpu().numpy())
        except Exception as e:
            print("skip image:", p, e)               # skip, do NOT insert zeros
    return np.mean(embs, axis=0) if embs else None

img_feats = {sid: image_embedding(g["image_path"]) for sid, g in df.groupby("sample_id")}
keep = [sid for sid in runs.index if img_feats.get(sid) is not None]
runs = runs.loc[keep]
X_img = np.vstack([img_feats[s] for s in keep])
X_sen = runs[sensor_cols].to_numpy(float)
y = runs["label"].to_numpy()
food = runs["food"].to_numpy()

# add food as a feature so the model can use different baselines for jam vs banana
X_sen = np.hstack([X_sen, (food == "jam").astype(float)[:, None]])

# ---------------------------------------------------------------- models (stratified CV by run)
def make_sensor_model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))

def make_image_model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced", C=0.05))

classes = np.array(sorted(set(y)))
n_splits = min(5, min(np.unique(y, return_counts=True)[1]))
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

def fuse(p_sen, p_img, w_sen=0.6):
    return w_sen * p_sen + (1 - w_sen) * p_img

oof = {"sensor": np.zeros((len(y), len(classes))),
       "image": np.zeros((len(y), len(classes))),
       "fused": np.zeros((len(y), len(classes)))}
for tr, te in skf.split(X_sen, y):
    ms, mi = make_sensor_model().fit(X_sen[tr], y[tr]), make_image_model().fit(X_img[tr], y[tr])
    ps, pi = ms.predict_proba(X_sen[te]), mi.predict_proba(X_img[te])
    oof["sensor"][te], oof["image"][te], oof["fused"][te] = ps, pi, fuse(ps, pi)

for name, P in oof.items():
    pred = classes[P.argmax(1)]
    print(f"\n===== {name.upper()} model (cross-validated by run) =====")
    print(classification_report(y, pred, zero_division=0))
    print("confusion matrix, rows=true, cols=pred", list(classes))
    print(confusion_matrix(y, pred, labels=classes))

# ---------------------------------------------------------------- results split by food (same cross-validated predictions)
for f in ("jam", "banana"):
    mask = food == f
    print(f"\n################ {f.upper()} only: {mask.sum()} runs ################")
    for name, P in oof.items():
        pred = classes[P[mask].argmax(1)]
        acc = (pred == y[mask]).mean()
        print(f"\n--- {name.upper()} model on {f}: accuracy {acc:.2f} ({int((pred == y[mask]).sum())}/{mask.sum()}) ---")
        present = [c for c in classes if (y[mask] == c).any()]
        print(classification_report(y[mask], pred, labels=present, zero_division=0))
        print("confusion matrix, rows=true, cols=pred", [str(c) for c in present])
        print(confusion_matrix(y[mask], pred, labels=present))

# ---------------------------------------------------------------- final fit on all runs + save
final_sensor = make_sensor_model().fit(X_sen, y)
final_image = make_image_model().fit(X_img, y)
joblib.dump({"sensor": final_sensor, "image": final_image,
             "classes": classes, "sensor_cols": sensor_cols, "w_sen": 0.6},
            BASE_DIR / "spoilage_fused_model.joblib")
print("\nSaved spoilage_fused_model.joblib")