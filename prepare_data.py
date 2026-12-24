from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

# CSV file dhoondhna
possible_csvs = [
    BASE_DIR / "readings" / "experiment_log_covered_box.csv",
    BASE_DIR / "experiment_log_covered_box.csv",
    BASE_DIR / "readings" / "data.csv",
    BASE_DIR / "data.csv",
]

csv_path = next((p for p in possible_csvs if p.exists()), None)
if csv_path is None:
    raise FileNotFoundError("CSV file nahi mili. Kripya script mein CSV ka exact path check karein.")

df = pd.read_csv(csv_path)
print("Loaded CSV:", csv_path)
print("Initial total rows:", len(df))

# Sample ID se fruit aur freshness label nikalna
stage_map = {"F": "Fresh", "M": "Medium", "S": "Spoiled"}

def parse_sample_id(sid):
    if pd.isna(sid):
        return pd.Series([None, None])
    parts = str(sid).strip().split("_")
    fruit = parts[0].upper() if len(parts) > 0 else None
    code = parts[1].upper() if len(parts) > 1 else None
    stage = stage_map.get(code, code)
    return pd.Series([fruit, stage])

df[["fruit", "freshness"]] = df["sample_id"].apply(parse_sample_id)

# Banana ke liye sirf BOX wali readings rakhna (bina box wali banana readings hataana)
def is_valid_reading(row):
    sid = str(row.get("sample_id", "")).upper()
    ipath = str(row.get("image_path", "")).upper()
    has_box = ("BOX" in sid) or ("BOX" in ipath)
    if row.get("fruit") == "BANANA":
        return has_box
    return True

df = df[df.apply(is_valid_reading, axis=1)].copy()
print("Rows after excluding non-box banana readings:", len(df))

# Image path resolve karna (Windows '\' ko '/' mein badal kar)
image_roots = [BASE_DIR, BASE_DIR / "readings"]

def resolve_img(rel_path):
    if pd.isna(rel_path):
        return None
    norm = str(rel_path).strip().replace("\\", "/")
    for root in image_roots:
        full_p = root / norm
        if full_p.exists():
            return str(full_p.resolve())
    return None

df["resolved_image_path"] = df["image_path"].apply(resolve_img)

valid_count = df["resolved_image_path"].notna().sum()
print(f"Found images: {valid_count} / {len(df)}")
print("\nSamples count by fruit & freshness:")
print(df.groupby(["fruit", "freshness"], dropna=False).size())

# Clean dataset save karna
clean_df = df.dropna(subset=["resolved_image_path"]).reset_index(drop=True)
out_dir = BASE_DIR / "dataset"
out_dir.mkdir(parents=True, exist_ok=True)
out_file = out_dir / "prepared_data.csv"
clean_df.to_csv(out_file, index=False)
print("\nSaved clean CSV to:", out_file)