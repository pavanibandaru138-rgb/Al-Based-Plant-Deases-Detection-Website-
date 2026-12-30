"""AI-Based Plant Disease Detection Web App (Streamlit).

A 100% free, local, open-source web application that analyzes uploaded or
sample leaf images using computer-vision color/texture features and a
scikit-learn RandomForest classifier, then provides actionable care guides.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.model import extract_leaf_features, predict_leaf, train_classifier

BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "data" / "plant_features.csv"
INFO_JSON = BASE_DIR / "data" / "disease_info.json"
SAMPLES_DIR = BASE_DIR / "data" / "sample_leaves"

st.set_page_config(
    page_title="Plant Disease Detection AI",
    page_icon="🌿",
    layout="wide",
)


@st.cache_resource
def load_model_bundle():
    return train_classifier(DATA_CSV)


@st.cache_data
def load_disease_info() -> dict:
    with INFO_JSON.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    st.title("🌿 AI Plant Disease Detection")
    st.caption(
        "Upload a leaf photo or choose a sample leaf below for instant local "
        "diagnosis, confidence scores, and treatment guidance."
    )

    clf, val_acc, dataset_df = load_model_bundle()
    disease_info = load_disease_info()

    # Sidebar
    st.sidebar.header("Model Info")
    st.sidebar.metric("Validation Accuracy", f"{val_acc * 100:.1f}%")
    st.sidebar.write(f"Training Samples: **{len(dataset_df)}**")
    st.sidebar.write("Classes: Healthy, Early Blight, Powdery Mildew, Leaf Rust")

    input_mode = st.sidebar.radio(
        "Image Source",
        options=["Use Sample Leaf", "Upload Leaf Image"],
        index=0,
    )

    selected_image: Image.Image | None = None
    image_name = ""

    if input_mode == "Upload Leaf Image":
        uploaded = st.file_uploader(
            "Upload a clear leaf image (JPG/PNG)", type=["jpg", "jpeg", "png"]
        )
        if uploaded is not None:
            selected_image = Image.open(uploaded)
            image_name = uploaded.name
    else:
        sample_files = sorted(SAMPLES_DIR.glob("*.png"))
        sample_labels = {p.stem.replace("_", " ").title(): p for p in sample_files}
        choice = st.selectbox("Select a sample leaf", options=list(sample_labels.keys()))
        if choice:
            selected_image = Image.open(sample_labels[choice])
            image_name = sample_labels[choice].name

    tab_diag, tab_library = st.tabs(["Leaf Diagnosis", "Disease Library"])

    with tab_diag:
        if selected_image is None:
            st.info("Upload a leaf image or switch to a sample leaf in the sidebar.")
            return

        col_img, col_res = st.columns([1, 1.3])
        with col_img:
            st.subheader("Input Leaf")
            st.image(selected_image, caption=image_name, use_container_width=True)

        features = extract_leaf_features(selected_image)
        result = predict_leaf(clf, features)
        label = result["label"]
        confidence = result["confidence"]
        info = disease_info.get(label, {})

        with col_res:
            st.subheader("Diagnosis Result")
            m1, m2 = st.columns(2)
            m1.metric("Predicted Condition", label)
            m2.metric("Confidence", f"{confidence * 100:.1f}%")

            st.write(f"**Severity:** {info.get('severity', 'Unknown')}")
            st.write(f"**Key Symptoms:** {info.get('symptoms', '-')}")
            st.write(f"**Likely Cause:** {info.get('causes', '-')}")

            st.markdown("**Recommended Treatment:**")
            for step in info.get("treatment", []):
                st.markdown(f"- {step}")
            st.write(f"**Prevention:** {info.get('prevention', '-')}")

        st.divider()
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Class Probabilities")
            prob_df = pd.DataFrame(
                list(result["probabilities"].items()),
                columns=["Condition", "Probability"],
            ).sort_values("Probability", ascending=False)
            st.bar_chart(prob_df.set_index("Condition"))

        with c_right:
            st.subheader("Extracted Leaf Features")
            feat_df = pd.DataFrame(
                list(features.items()), columns=["Feature", "Value"]
            )
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

    with tab_library:
        st.subheader("Plant Disease Reference Guide")
        for name, details in disease_info.items():
            with st.expander(f"{name} — Severity: {details['severity']}"):
                st.write(f"**Symptoms:** {details['symptoms']}")
                st.write(f"**Causes:** {details['causes']}")
                st.markdown("**Treatment:**")
                for step in details["treatment"]:
                    st.markdown(f"- {step}")
                st.write(f"**Prevention:** {details['prevention']}")


if __name__ == "__main__":
    main()
