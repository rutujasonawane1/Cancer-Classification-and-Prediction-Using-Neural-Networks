"""Interactive Streamlit UI for Breast Cancer Classification and Prediction."""

from __future__ import annotations

import json

import streamlit as st

from src.data_loader import load_data
from src.predict import predict_tumor
from src.preprocess import METADATA_PATH

st.set_page_config(
    page_title="Cancer Classification Using Neural Networks",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Cancer Classification and Prediction Using Neural Networks")
st.caption("Breast Cancer Wisconsin Dataset • TensorFlow/Keras MLP Prototype")

st.warning(
    "**Clinical / Educational Disclaimer:** This application is an educational decision-support "
    "prototype trained on the public Breast Cancer Wisconsin dataset. It is **not** a medical "
    "device and must **not** be used for actual medical diagnosis or treatment decisions."
)

if not METADATA_PATH.exists():
    st.error(
        "Model artifacts were not found. Please run `python -m src.train` in your terminal first."
    )
    st.stop()

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

feature_names = metadata["feature_names"]
feature_stats = metadata["feature_stats"]

# Quick-load sample selector
st.sidebar.header("Quick Load Example")
preset = st.sidebar.radio(
    "Initialize feature values with:",
    options=["Training Mean", "Sample Benign (0)", "Sample Malignant (1)"],
)

if preset == "Training Mean":
    defaults = {name: float(feature_stats[name]["mean"]) for name in feature_names}
else:
    X_demo, y_demo = load_data()
    target_val = 0 if "Benign" in preset else 1
    idx = int(y_demo[y_demo == target_val].index[0])
    defaults = X_demo.iloc[idx].to_dict()

# Group 30 features into Mean, Error, and Worst expanders
groups = {
    "Mean Measurements (10)": [f for f in feature_names if f.startswith("mean ")],
    "Standard Error Measurements (10)": [f for f in feature_names if f.endswith(" error")],
    "Worst (Largest) Measurements (10)": [f for f in feature_names if f.startswith("worst ")],
}

inputs = {}
for group_title, cols in groups.items():
    with st.expander(group_title, expanded=(group_title.startswith("Mean"))):
        grid = st.columns(2)
        for i, name in enumerate(cols):
            stats = feature_stats[name]
            step = max((stats["max"] - stats["min"]) / 100.0, 1e-4)
            with grid[i % 2]:
                inputs[name] = st.number_input(
                    label=name.title(),
                    value=float(defaults[name]),
                    step=float(step),
                    format="%.5f",
                    key=f"feat_{preset}_{name}",
                )

st.divider()
if st.button("Predict Tumor Class", type="primary", use_container_width=True):
    result = predict_tumor(inputs)
    col1, col2, col3 = st.columns(3)
    with col1:
        label = result["prediction"]
        if result["class_id"] == 0:
            st.success(f"### Prediction: {label} (0)")
        else:
            st.error(f"### Prediction: {label} (1)")
    with col2:
        st.metric("Confidence Score", f"{result['confidence'] * 100:.2f}%")
    with col3:
        st.metric("Malignancy Probability", f"{result['malignant_prob'] * 100:.2f}%")

    st.progress(float(result["malignant_prob"]), text="Estimated Probability of Malignancy (Class 1)")

    if result["warnings"]:
        with st.expander(f"Out-of-range warnings ({len(result['warnings'])})"):
            for w in result["warnings"]:
                st.write(f"- {w}")
