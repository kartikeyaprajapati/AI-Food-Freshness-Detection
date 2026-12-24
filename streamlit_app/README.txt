FOODFRESH AI STREAMLIT INTEGRATION

Copy app.py and streamlit_engine.py into your existing streamlit_app folder.
Keep models/ and readings/ in the project root (same level as streamlit_app/).

Run from the project root after activating .venv:
  pip install streamlit opencv-python pyserial numpy pandas joblib torch torchvision pillow
  streamlit run streamlit_app/app.py

Configuration matches your supplied live_engine.py:
  COM port: COM13
  Camera index: 1
  Banana: 5 minutes, capture every 30 seconds
  Jam: 15 minutes, capture every 60 seconds

Close Arduino Serial Monitor before starting. Model 2 is not loaded or used.
A manually stopped experiment will not produce a final prediction.
Class percentages are normalized model probabilities among the selected food's classes,
not a physical measurement of the percentage of food that is fresh.
Streamlit 1.37+ is required for the live fragment refresh.
