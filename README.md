# AI Plant Disease Detection Website

A 100% free, open-source, locally runnable AI web application for detecting common plant leaf diseases and providing treatment guidance.

## Overview
This project uses Python, Pillow, NumPy, and `scikit-learn` (`RandomForestClassifier`) inside an interactive **Streamlit** dashboard. It extracts color, lesion-ratio, and texture features from uploaded or sample leaf images, predicts the most likely condition (`Healthy`, `Early Blight`, `Powdery Mildew`, or `Leaf Rust`), and displays confidence scores and care steps.

## Features
- **Instant Diagnosis**: Upload a JPG/PNG leaf image or test immediately with 4 included sample leaf images.
- **Zero Paid APIs**: Runs completely offline using open-source libraries.
- **Explainable Metrics**: Displays class probability charts alongside extracted RGB, brown-spot, white-patch, and rust-spot ratios.
- **Disease Library**: Built-in reference guide with symptoms, causes, treatments, and prevention tips.

## Tech Stack
- Python 3.10+
- Streamlit
- scikit-learn
- pandas & NumPy
- Pillow (PIL)

## Project Structure
```text
plant_disease_detection/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── plant_features.csv
│   ├── disease_info.json
│   └── sample_leaves/
│       ├── healthy_leaf.png
│       ├── early_blight_leaf.png
│       ├── powdery_mildew_leaf.png
│       └── leaf_rust_leaf.png
└── src/
    ├── __init__.py
    └── model.py
```

## Setup & Run
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
