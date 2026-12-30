"""Feature extraction and scikit-learn RandomForest classifier for plant leaves."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

FEATURE_COLS = [
    "mean_r_ratio",
    "mean_g_ratio",
    "mean_b_ratio",
    "brown_spot_pct",
    "white_patch_pct",
    "rust_spot_pct",
    "brightness_std",
]


def extract_leaf_features(image: Image.Image) -> dict[str, float]:
    """Extract normalized RGB, spot-ratio, and texture features from a leaf image."""
    img = image.convert("RGB").resize((256, 256))
    arr = np.asarray(img, dtype=np.float32)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Mask out bright neutral background pixels (off-white/gray)
    is_bg = (r > 225) & (g > 225) & (b > 225)
    mask = ~is_bg
    if mask.sum() < 100:
        mask = np.ones_like(r, dtype=bool)

    rm, gm, bm = r[mask], g[mask], b[mask]
    total = rm + gm + bm + 1e-6

    mean_r_ratio = float(np.mean(rm / total))
    mean_g_ratio = float(np.mean(gm / total))
    mean_b_ratio = float(np.mean(bm / total))

    # Color heuristic masks for common foliar symptoms
    brown_mask = (rm > 70) & (rm < 165) & (gm > 35) & (gm < 120) & (bm < 75) & (rm > gm)
    white_mask = (rm > 190) & (gm > 195) & (bm > 190) & (np.abs(rm - gm) < 25)
    rust_mask = (rm > 155) & (gm > 55) & (gm < 145) & (bm < 80) & ((rm - gm) > 45)

    gray = 0.299 * rm + 0.587 * gm + 0.114 * bm
    brightness_std = float(np.std(gray))

    return {
        "mean_r_ratio": round(mean_r_ratio, 4),
        "mean_g_ratio": round(mean_g_ratio, 4),
        "mean_b_ratio": round(mean_b_ratio, 4),
        "brown_spot_pct": round(float(np.mean(brown_mask)), 4),
        "white_patch_pct": round(float(np.mean(white_mask)), 4),
        "rust_spot_pct": round(float(np.mean(rust_mask)), 4),
        "brightness_std": round(brightness_std, 2),
    }


def train_classifier(csv_path: Path) -> tuple[RandomForestClassifier, float, pd.DataFrame]:
    """Train a RandomForest model on the synthetic leaf-feature dataset."""
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=180, random_state=42)
    clf.fit(X_train, y_train)
    acc = float(clf.score(X_test, y_test))
    return clf, acc, df


def predict_leaf(
    clf: RandomForestClassifier, features: dict[str, float]
) -> dict[str, Any]:
    """Return predicted disease class and per-class probability distribution."""
    X_in = pd.DataFrame([features])[FEATURE_COLS]
    probs = clf.predict_proba(X_in)[0]
    classes = list(clf.classes_)
    top_idx = int(np.argmax(probs))
    return {
        "label": classes[top_idx],
        "confidence": float(probs[top_idx]),
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(classes, probs)},
    }
