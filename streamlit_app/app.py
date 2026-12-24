
import streamlit as st
import pandas as pd
from pathlib import Path
from streamlit_engine import FoodFreshEngine

st.set_page_config(page_title="FoodFresh AI", page_icon="🥗", layout="wide")
st.markdown("""

<style>
/* Fix text visibility inside Streamlit alert boxes */
[data-testid="stAlert"] {
    background-color: #e2e8f0 !important;
    border-radius: 12px;
}

[data-testid="stAlert"] * {
    color: #172033 !important;
}

/* Improve text visibility in About section */
[data-testid="stMarkdownContainer"] p {
    color: #e2e8f0;
}
/* Main background and default text */
.stApp {
    background: #0b1220;
    color: #f8fafc;
}

[data-testid="stAppViewContainer"] {
    background: #0b1220;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111c2e;
}

[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}

/* All headings and normal text */
h1, h2, h3, h4, h5, h6,
p, label, li,
.stMarkdown,
.stMarkdown p,
.stCaption,
[data-testid="stWidgetLabel"],
[data-testid="stMarkdownContainer"] {
    color: #f8fafc;
}

/* Hero section */
.hero {
    padding: 1.5rem;
    border-radius: 18px;
    background: linear-gradient(120deg,#142b2b,#17243a);
    border: 1px solid #29445a;
}

.hero h1 {
    color: #4ade80 !important;
    margin: 0;
}

.hero p {
    color: #b6c6d8 !important;
}

/* Cards */
.card {
    background: #17243a;
    border: 1px solid #26364f;
    padding: 1rem;
    border-radius: 14px;
    min-height: 95px;
    color: #f8fafc !important;
}

.card .val {
    font-size: 1.5rem;
    font-weight: 750;
    color: #4ade80 !important;
}

/* Radio buttons and select boxes */
[data-testid="stRadio"] label,
[data-testid="stSelectbox"] label {
    color: #f8fafc !important;
}

[data-testid="stRadio"] p {
    color: #f8fafc !important;
}

/* Inputs */
input, textarea {
    color: #f8fafc !important;
}

/* Buttons */
div.stButton > button {
    background: #16a34a;
    color: white !important;
    border: 0;
    border-radius: 10px;
    min-height: 2.7rem;
    font-weight: 700;
}

div.stButton > button:hover {
    background: #15803d;
    color: white !important;
}

/* Tables */
[data-testid="stTable"],
[data-testid="stDataFrame"] {
    color: #f8fafc;
}
</style>

""", unsafe_allow_html=True)

BASE = Path(__file__).resolve().parent.parent

@st.cache_resource
def get_engine():
    return FoodFreshEngine(BASE, com_port="COM13", baud_rate=115200, camera_index=1)

try:
    engine = get_engine()
except Exception as e:
    st.error(f"Engine/model load failed: {e}")
    st.stop()

def card(label, value):
    st.markdown(f'<div class="card"><div>{label}</div><div class="val">{value}</div></div>', unsafe_allow_html=True)

def result_panel(s):
    p = s.get("prediction")
    if not p: return
    label = p["prediction"].split("_",1)[-1]
    st.subheader(("Final" if s.get("prediction_type")=="Final" else "Provisional") + f" prediction: {label}")
    st.write(f"Model class: **{p['prediction']}**")
    st.write(f"Original model probability: **{p['confidence']:.2f}%**")
    st.write(f"Confidence within selected food: **{p['fruit_confidence']:.2f}%**")
    st.markdown("**Class probabilities (normalized within selected food)**")
    for name, value in p["class_probabilities"].items():
        st.write(f"{name}: {value:.2f}%")
        st.progress(max(0.0,min(1.0,value/100)))
    if s.get("prediction_type") == "Final":
        st.success(f"This food sample is predicted to be **{label}**.")
        st.caption("Experimental AI prediction; not a laboratory food-safety certification.")
    else:
        st.warning("Provisional result only. Wait until the full collection period finishes.")

def live_panel():
    s = engine.snapshot()
    a,b,c,d = st.columns(4)
    with a: card("Status",s["status"].title())
    with b: card("Captures",f"{s['captures']} / {s['target']}")
    with c: card("Time remaining",f"{int(s['remaining']//60):02d}:{int(s['remaining']%60):02d}")
    with d: card("Food",s["food"] or "—")
    st.progress(min(1.0,s["elapsed"]/s["duration"]) if s["duration"] else 0.0)
    left,right=st.columns([1.35,1])
    with left:
        st.subheader("📷 Live camera")
        if s["frame"] is not None: st.image(s["frame"],channels="RGB",use_container_width=True)
        else: st.info("Camera preview appears after starting.")
    with right:
        st.subheader("🌡️ BME688 readings")
        x=s["sensor"]
        if x:
            card("Temperature",f"{x['temperature_c']:.2f} °C")
            card("Humidity",f"{x['humidity_percent']:.2f}%")
            card("Pressure",f"{x['pressure_hpa']:.2f} hPa")
            card("Gas resistance",f"{x['gas_resistance_kohm']:.2f} kΩ")
        else: st.warning("Waiting for ESP32. Close Arduino Serial Monitor and check COM13.")
    st.caption(s["message"])
    if s.get("error"): st.error(s["error"])
    result_panel(s)
    if s["status"] in ("starting","running"):
        if st.button("Stop experiment"): engine.stop(); st.rerun()

with st.sidebar:
    st.title("🥗 FruitFresh AI")
    st.caption("Multimodal Food Analysis • Model 1")
    page=st.radio("Navigation",["Dashboard","Freshness Prediction","Sensor Monitoring","Experiment History","About Project"])

if page=="Dashboard":
    st.markdown('<div class="hero"><h1>FruitFresh AI</h1><p>AI-Based Multimodal Fruit Freshness and Spoilage Detection</p></div>',unsafe_allow_html=True)
    a,b,c=st.columns(3)
    with a: card("AI Architecture","Model  • Multimodal Fusion")
    with b: card("Computer Vision","MobileNetV2")
    with c: card("Sensor","ESP32 + BME688")
    st.subheader("Start a fruit analysis")
    food=st.radio("Choose fruit",["Banana","Jam"],horizontal=True)
    st.info("Banana: 5 minutes, one capture every 30 seconds." if food=="Banana" else "Jam: 15 minutes, one capture every 60 seconds.")
    state=engine.snapshot()
    if state["status"] in ("starting","running"):
        st.warning("An experiment is already running. Open Freshness Prediction to monitor it.")
    elif st.button("▶ Start Freshness Analysis",use_container_width=True):
        try: engine.start(food); st.success(f"{food} experiment started."); st.rerun()
        except Exception as e: st.error(str(e))
    st.divider()
    st.subheader("Analysis pipeline")
    x,y,z=st.columns(3)
    with x: card("01 • Capture","Camera images")
    with y: card("02 • Measure","BME688 sensor")
    with z: card("03 • Predict","Multimodel")

elif page=="Freshness Prediction":
    st.title("🔍 Freshness Prediction")
    s=engine.snapshot()
    if s["status"]=="idle": st.info("Start an experiment from Dashboard.")
    elif s["status"] not in ("starting", "running"):
        live_panel()

elif page=="Sensor Monitoring":
    st.title("🌡️ Sensor Monitoring")
    s=engine.snapshot(); x=s["sensor"]
    if x:
        a,b,c,d=st.columns(4)
        with a: card("Temperature",f"{x['temperature_c']:.2f} °C")
        with b: card("Humidity",f"{x['humidity_percent']:.2f}%")
        with c: card("Pressure",f"{x['pressure_hpa']:.2f} hPa")
        with d: card("Gas resistance",f"{x['gas_resistance_kohm']:.2f} kΩ")
    else: st.info("Sensor readings appear during an active experiment.")

elif page=="Experiment History":
    st.title("📊 Experiment History")
    folder=BASE/"readings"/"live_runs"
    files=sorted(folder.glob("*.csv"),key=lambda p:p.stat().st_mtime,reverse=True) if folder.exists() else []
    if not files: st.info("No experiment records found yet.")
    else:
        chosen=st.selectbox("Select experiment",files,format_func=lambda p:p.name)
        df=pd.read_csv(chosen); st.dataframe(df,use_container_width=True)
        st.download_button("Download CSV",chosen.read_bytes(),file_name=chosen.name,mime="text/csv")

else:
    st.title("About FruitFresh AI")
    st.caption("Project overview • Methodology • Classes • Baseline analysis • Findings")

    st.error(
        "**WARNING — EXPERIMENTAL RESULTS:** This is an academic research prototype. "
        "Its predictions are experimental, based on a small dataset and controlled-box trials. "
        "They are not a laboratory food-safety test or certification. Do not use this system "
        "alone to decide whether food is safe to eat."
    )

    st.header("Project Team and Academic Details")
    st.markdown(
        """
        **University:** Rajiv Gandhi Proudyogiki Vishwavidyalaya (RGPV), Bhopal

        **Degree:** Bachelor of Technology (B.Tech) — Computer Science & Engineering

        **Institute:** Prestige Institute of Engineering, Management and Research (PIEMR), Indore, Madhya Pradesh

        **Academic Session:** 2026–2027

        **Project Guide:** Dr. Rupali Pathak

        **Project Group**
        - **Group Leader:** Kartikeya Prajapati — 0863CS231083
        - Kumkum Mangre — 0863CS231091
        - Prafulla Modi — 0863CS231120
        - Manish Kumar Tiwari — 0863CS231096
        """
    )

    st.header("1. Project Overview")
    st.write(
        "**AI-Based Multimodal Food Freshness and Spoilage Detection Using Computer Vision "
        "and Sensor Fusion** is a prototype that studies food condition by combining "
        "camera images with environmental/gas-sensor readings."
    )
    st.write(
        "The system currently supports **Banana** and **Jam**. It captures images and "
        "BME688 readings inside a closed test box, extracts useful features, and sends "
        "the combined features to the trained **Model 1** classifier."
    )

    st.header("2. What is a Class?")
    st.write(
        "In machine learning, a **class** is a category or label that the model learns to "
        "recognize. During training, each sample is associated with a known class. During "
        "prediction, the model estimates which learned class best matches the new sample."
    )
    st.table(pd.DataFrame([
        {"Food": "Banana", "Class 1": "Fresh", "Class 2": "Medium", "Class 3": "Spoiled"},
        {"Food": "Jam", "Class 1": "Fresh", "Class 2": "Not available in current dataset", "Class 3": "Spoiled"},
    ]))
    st.info(
        "**Important class difference:** Banana currently has 3 labels (Fresh, Medium, "
        "Spoiled), while Jam has only 2 labels (Fresh, Spoiled). Therefore, the current "
        "Jam model cannot output a separate Medium class. A mildly spoiled Jam sample may "
        "still be classified as either Fresh or Spoiled; its probability is not a physical "
        "measurement of how spoiled the food is."
    )
    st.write(
        "**Class probability / confidence** is the model's estimated support for a class. "
        "For example, Fresh 46.83% and Spoiled 53.17% means Spoiled received the larger "
        "normalized score for that Jam prediction. It does **not** mean the Jam is 53.17% spoiled."
    )

    st.header("3. Project Type and AI Method")
    st.markdown(
        "- **Project type:** Supervised Machine Learning + Computer Vision + Sensor Fusion.\n"
        "- **Computer Vision:** MobileNetV2 (pretrained feature extractor) converts each food image into a 1,280-value feature vector.\n"
        "- **Sensor processing:** BME688 readings are converted into five time-series features.\n"
        "- **Fusion:** Image features and sensor features are combined into one feature vector (1,285 features) for Model 1.\n"
        "- **Classifier:** Random Forest classifier predicts the food-specific freshness class.\n"
        "- **Current live model:** Updated Model 1 only. Model 2 is not used by the live application."
    )

    st.header("4. Hardware and Data Collected")
    st.markdown(
        "- **ESP32 + BME688:** temperature, humidity, pressure and gas resistance.\n"
        "- **Camera:** captures the sample at regular intervals.\n"
        "- **Closed test box:** holds the sample, sensor and camera during each run.\n"
        "- **Banana experiment:** approximately 5 minutes, one capture every 30 seconds.\n"
        "- **Jam experiment:** approximately 15 minutes, one capture every 60 seconds."
    )
    st.caption(
        "Pressure is recorded by the sensor, while the current five-feature model uses "
        "gas change, late gas slope, humidity change, temperature change and gas-humidity correlation."
    )

    st.header("5. System Workflow")
    st.markdown(
        "1. **Select food:** choose Banana or Jam in the Dashboard.\n"
        "2. **Start capture:** the camera and ESP32/BME688 collection begin.\n"
        "3. **Collect time-series data:** sensor readings and images are saved at the selected interval.\n"
        "4. **Establish run baseline:** the first sensor reading of that run is used as its baseline.\n"
        "5. **Extract sensor features:** calculate gas change %, late gas slope, humidity change, temperature change and gas-humidity correlation.\n"
        "6. **Extract image features:** normalize lighting, apply MobileNetV2 preprocessing and average image features for the run.\n"
        "7. **Fuse features:** join 5 sensor features with 1,280 image features.\n"
        "8. **Predict:** Model 1 returns the food-specific class and class probabilities.\n"
        "9. **Display and save:** show provisional/final results and save the experiment readings for history."
    )

    st.header("6. Why Baseline Comparison is Used")
    st.write(
        "Raw sensor values can differ between runs because room temperature/humidity and "
        "test-box residue can change. So each run is compared with **its own first reading** "
        "instead of comparing only absolute gas values. This helps focus on how the readings "
        "change during that sample's experiment."
    )
    st.markdown(
        r"**Gas change (%)** = `((last gas resistance − first gas resistance) / first gas resistance) × 100`"
    )
    st.write(
        "The final gas value is averaged over the last three readings to reduce noise. "
        "Late slope measures the gas trend after the first third of the run, when the initial "
        "box-closing transient is expected to settle."
    )

    st.subheader("Jam — Fresh vs Spoiled (mean over 10 runs per class)")
    st.table(pd.DataFrame([
        {"Feature": "Gas resistance change vs baseline", "Fresh": "-2.6%", "Spoiled": "-13.8%"},
        {"Feature": "Late slope (% per reading)", "Fresh": "0.00", "Spoiled": "-0.67"},
        {"Feature": "Humidity change (points)", "Fresh": "+1.7", "Spoiled": "+6.5"},
        {"Feature": "Temperature change (°C)", "Fresh": "0.00", "Spoiled": "-0.92"},
        {"Feature": "Gas-humidity correlation", "Fresh": "-0.38", "Spoiled": "-0.92"},
    ]))
    st.write(
        "In these trials, Fresh Jam gas resistance stayed nearly flat, while Spoiled Jam "
        "showed a larger decrease and a stronger negative gas-humidity relationship. "
        "A nearest-centroid classifier with leave-one-out validation classified 18/20 Jam "
        "runs correctly (90%) using all five sensor features; gas change alone achieved 85%."
    )

    st.subheader("Banana — Fresh vs Medium vs Spoiled (mean over 5 runs per class)")
    st.table(pd.DataFrame([
        {"Feature": "Gas resistance change vs baseline", "Fresh": "-3.6%", "Medium": "-8.5%", "Spoiled": "-8.4%"},
        {"Feature": "Late slope (% per reading)", "Fresh": "-0.01", "Medium": "-0.41", "Spoiled": "-0.44"},
        {"Feature": "Humidity change (points)", "Fresh": "+2.2", "Medium": "+1.5", "Spoiled": "+3.7"},
        {"Feature": "Gas-humidity correlation", "Fresh": "-0.33", "Medium": "-0.80", "Spoiled": "-0.92"},
    ]))
    st.write(
        "Fresh Banana showed a smaller gas-resistance drop and flatter late trend. "
        "Medium and Spoiled Banana were much closer to each other on these sensor features. "
        "Fresh vs Medium had AUC 1.00 and Fresh vs Spoiled had AUC 0.96 using final gas change."
    )

    st.header("7. Main Findings")
    st.markdown(
        "- Across both foods, Fresh samples generally showed a smaller gas-resistance drop and a flatter late trend.\n"
        "- Spoiled samples generally showed a larger gas-resistance decrease and a stronger negative gas-humidity relationship.\n"
        "- The first 2–4 minutes after closing the box can contain a transient: temperature may fall, humidity may rise and gas resistance may drop.\n"
        "- For Banana, the current sensor features distinguish Fresh from Medium/Spoiled better than they distinguish Medium from Spoiled.\n"
        "- For Jam, the baseline sensor analysis found useful separation between Fresh and Spoiled, but some Spoiled runs behaved like Fresh and need label/sample review."
    )

    st.header("8. Current AI Model Result — Keep Separate from Baseline Analysis")
    st.warning(
        "The baseline figures above come from the separate sensor-analysis report and its "
        "nearest-centroid evaluation. They are **not** the accuracy of the live multimodal Random Forest Model 1."
    )
    st.markdown(
        "- Model 1 combines camera-derived image features with sensor-derived features.\n"
        "- The current training/test split contains only 28 training samples and 7 test samples.\n"
        "- The latest Model 1 test result was 7/7 correct (100%) on this small held-out test set. "
        "This is preliminary and does not establish reliable real-world accuracy.\n"
        "- The recent Jam live run showed Spoiled 53.17% vs Fresh 46.83%. This was a close "
        "model decision, not a measurement that the Jam was 53.17% spoiled."
    )

    st.header("9. Limitations")
    st.markdown(
        "- The dataset is small: the baseline report describes 5 runs per Banana class and 10 runs per Jam class.\n"
        "- Jam has no Medium class yet.\n"
        "- Banana Medium and Spoiled are difficult to separate using the current sensor features.\n"
        "- Runs were collected at different times/days, so ambient conditions can vary.\n"
        "- Residue from a previous sample may affect the next run's baseline.\n"
        "- The two foods were recorded on different days and should not be directly compared by raw values.\n"
        "- The available baseline report did not include the open-air baseline readings."
    )

    st.header("10. Future Improvements")
    st.markdown(
        "- Collect more samples for every class, especially Medium Banana.\n"
        "- Add a Medium / early-spoilage class for Jam with clearly defined labeling criteria.\n"
        "- Air the test box for a fixed time between experiments and record that interval.\n"
        "- Add open-air baseline readings and evaluate whether they reduce ambient effects.\n"
        "- Validate the model on more independent samples, days and environments.\n"
        "- Continue comparing camera-only, sensor-only and fused predictions on a larger dataset."
    )

    st.caption(
        "Baseline comparison source: uploaded report, “Food Spoilage Gas-Sensor Analysis: "
        "Banana and Jam” (pages 1–4). Values are reported experimental averages, not universal thresholds."
    )

# Small periodic refresh while the collection is active (Streamlit 1.37+).
if page in ("Freshness Prediction","Sensor Monitoring") and engine.snapshot()["status"] in ("starting","running"):
    @st.fragment(run_every=1)
    def refresh_live():
        if page=="Freshness Prediction": live_panel()
        else:
            s=engine.snapshot(); x=s["sensor"]
            if x:
                cols=st.columns(4)
                vals=[("Temperature",f"{x['temperature_c']:.2f} °C"),("Humidity",f"{x['humidity_percent']:.2f}%"),("Pressure",f"{x['pressure_hpa']:.2f} hPa"),("Gas",f"{x['gas_resistance_kohm']:.2f} kΩ")]
                for col,(name,value) in zip(cols,vals):
                    with col: card(name,value)
            else: st.info("Waiting for ESP32 readings...")
    refresh_live()
