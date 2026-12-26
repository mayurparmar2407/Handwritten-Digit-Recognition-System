"""
Handwritten Digit Recognition System (Topic No. 6 - Deep Learning Project)
---------------------------------------------------------------------------
A complete end-to-end Deep Learning web application built with:
Python, TensorFlow / Keras (CNN & ANN), Scikit-learn, Pandas, NumPy,
Matplotlib, Seaborn, Plotly, Pillow, and Streamlit.

Dataset Connection & Validation:
- Automatically scans the project folder for a valid digit dataset file
  (.csv, .xlsx, .json) such as `Dataset.csv`, `mnist_train.csv`, or `train.csv`.
- Strictly validates file contents BEFORE loading and clearly reports invalid
  or mismatched files (e.g., a Kaggle Jupyter Notebook `.ipynb` JSON file
  accidentally saved or renamed as `Dataset.csv.ipynb` / `Dataset.csv`).
- Supports four seamless data sources:
    1. Local Dataset Folder (auto-detected & validated)
    2. Manual File Upload (.csv, .xlsx, .json)
    3. Official MNIST Dataset via TensorFlow / Keras (60,000 train + 10,000 test)
       with one-click CSV export (`Dataset.csv`) for project & GitHub submission
    4. Built-in Offline Handwritten Digits (sklearn `load_digits`, 1,797 real
       8x8 digits upsampled & centered to 28x28) as an offline fallback

Run instructions (Python 3.10 - 3.13 recommended for TensorFlow):
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations

import datetime as dt
import html
import inspect
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from PIL import Image, ImageFilter, ImageOps
from sklearn.datasets import load_digits
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# Optional Deep Learning backend (TensorFlow / Keras)
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    TF_AVAILABLE = True
    TF_VERSION = tf.__version__
    TF_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - environment dependent
    tf = None  # type: ignore[assignment]
    keras = None  # type: ignore[assignment]
    layers = None  # type: ignore[assignment]
    TF_AVAILABLE = False
    TF_VERSION = "Not installed"
    TF_IMPORT_ERROR = str(exc)

# Optional interactive drawing canvas component
try:
    from streamlit_drawable_canvas import st_canvas

    CANVAS_AVAILABLE = True
    CANVAS_PARAMS = set(inspect.signature(st_canvas).parameters.keys())
except Exception:  # pragma: no cover - environment dependent
    st_canvas = None  # type: ignore[assignment]
    CANVAS_AVAILABLE = False
    CANVAS_PARAMS = set()

# Optional joblib for saving sklearn fallback models
try:
    import joblib

    JOBLIB_AVAILABLE = True
except Exception:  # pragma: no cover
    joblib = None  # type: ignore[assignment]
    JOBLIB_AVAILABLE = False


# =============================================================================
# Constants & Configuration
# =============================================================================

APP_DIR = Path(__file__).resolve().parent
IMG_SIZE = 28
NUM_CLASSES = 10
DIGIT_LABELS = [str(i) for i in range(NUM_CLASSES)]

PREFERRED_DATASET_NAMES = [
    "Dataset.csv",
    "dataset.csv",
    "mnist_train.csv",
    "train.csv",
    "mnist_dataset.csv",
    "mnist.csv",
    "digits.csv",
    "Dataset.xlsx",
    "dataset.xlsx",
    "Dataset.json",
    "dataset.json",
    "Dataset.csv.ipynb",
    "dataset.csv.ipynb",
]

PAIRED_TEST_NAMES = [
    "mnist_test.csv",
    "test.csv",
    "Dataset_test.csv",
]

IGNORED_CSV_NAMES = {"predictions.csv", "submission.csv", "sample_submission.csv"}

MODEL_KERAS_PATH = APP_DIR / "digit_cnn_model.keras"
MODEL_META_PATH = APP_DIR / "digit_cnn_meta.json"
MODEL_SKLEARN_PATH = APP_DIR / "digit_mlp_sklearn.joblib"

LABEL_COL_CANDIDATES = ["label", "digit", "target", "class", "y", "labels", "output"]


# =============================================================================
# Styling
# =============================================================================

CUSTOM_CSS = """
<style>
.hdr-hero {
    padding: 1.1rem 1.35rem;
    border-radius: 14px;
    background: linear-gradient(125deg, #0f172a 0%, #1e3a8a 55%, #0ea5e9 100%);
    color: #f8fafc;
    margin-bottom: 1rem;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.hdr-hero h1 {
    margin: 0 0 0.25rem 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #ffffff;
}
.hdr-hero p {
    margin: 0;
    color: #e0f2fe;
    font-size: 0.95rem;
}
.hdr-badge {
    display: inline-block;
    padding: 0.16rem 0.6rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.16);
    color: #f0f9ff;
    margin-right: 0.4rem;
    margin-bottom: 0.45rem;
}
.pred-card {
    text-align: center;
    padding: 1.25rem 1rem;
    border-radius: 14px;
    border: 1px solid rgba(14, 165, 233, 0.45);
    background: linear-gradient(180deg, rgba(14, 165, 233, 0.12), rgba(30, 58, 138, 0.06));
}
.pred-digit {
    font-size: 4.5rem;
    font-weight: 800;
    line-height: 1.05;
    margin: 0.15rem 0;
}
.pred-conf {
    font-size: 1.05rem;
    font-weight: 600;
    opacity: 0.9;
}
</style>
"""


# =============================================================================
# File Inspection & Dataset Loading / Validation
# =============================================================================


def inspect_raw_file(data_bytes: bytes, filename: str) -> Optional[Dict[str, Any]]:
    """
    Inspect raw file bytes before tabular parsing to catch invalid or mismatched
    files (such as a Kaggle Jupyter Notebook JSON renamed to Dataset.csv.ipynb
    or Dataset.csv). Returns an issue dict if invalid, or None if safe to parse.
    """
    if not data_bytes or len(data_bytes.strip()) == 0:
        return {
            "kind": "empty",
            "title": f"`{filename}` is empty",
            "message": "The file contains 0 bytes of data.",
            "details": {},
        }

    ext = Path(filename).suffix.lower()
    head_text = data_bytes[:4096].decode("utf-8-sig", errors="replace").lstrip()

    # Detect HTML error pages / login redirects
    if re.match(r"^(<!doctype\s+html|<html\b)", head_text, flags=re.IGNORECASE):
        return {
            "kind": "html",
            "title": f"`{filename}` is an HTML web page, not a dataset",
            "message": (
                "This usually happens when saving a download link instead of the "
                "actual CSV/Excel/JSON dataset file."
            ),
            "details": {},
        }

    # Detect Jupyter Notebook JSON (even if renamed with .csv extension!)
    if ext == ".ipynb" or (head_text.startswith("{") and '"cells"' in head_text):
        try:
            nb = json.loads(data_bytes.decode("utf-8-sig", errors="strict"))
        except Exception:
            nb = None
        if isinstance(nb, dict) and "cells" in nb and "nbformat" in nb:
            cells = nb.get("cells", [])
            md_count = sum(1 for c in cells if c.get("cell_type") == "markdown")
            code_count = sum(1 for c in cells if c.get("cell_type") == "code")
            first_heading = ""
            mnist_refs = 0
            for cell in cells:
                src = "".join(cell.get("source", []))
                if not first_heading:
                    for line in src.splitlines():
                        if line.lstrip().startswith("#"):
                            first_heading = line.lstrip("# ").strip()[:120]
                            break
                if re.search(r"mnist|digit\s+recognizer|handwrit", src, flags=re.I):
                    mnist_refs += 1
            return {
                "kind": "jupyter_notebook",
                "title": f"`{filename}` is a Jupyter Notebook (`.ipynb`), NOT a CSV dataset",
                "message": (
                    "The file contains JSON notebook cells rather than tabular handwritten "
                    "digit pixel rows (`label, pixel0, ..., pixel783`). It cannot be used "
                    "to train a Deep Learning digit classifier directly."
                ),
                "details": {
                    "File Size (KB)": round(len(data_bytes) / 1024, 1),
                    "Total Cells": len(cells),
                    "Markdown Cells": md_count,
                    "Code Cells": code_count,
                    "MNIST / Digit Mentions": mnist_refs,
                    "nbformat": f"{nb.get('nbformat')}.{nb.get('nbformat_minor', 0)}",
                    "First Heading": first_heading or "(none)",
                },
            }

    return None


def find_local_dataset_files() -> Tuple[Optional[Path], Optional[Path], List[Path]]:
    """
    Search APP_DIR for a primary dataset file and an optional paired test CSV.
    Never scans parent folders so unrelated project files are never mixed in.
    """
    all_files = sorted(
        p for p in APP_DIR.iterdir()
        if p.is_file() and p.name.lower() not in IGNORED_CSV_NAMES
    )
    by_lower = {p.name.lower(): p for p in all_files}

    primary: Optional[Path] = None
    for name in PREFERRED_DATASET_NAMES:
        if name.lower() in by_lower:
            primary = by_lower[name.lower()]
            break

    if primary is None:
        data_candidates = [
            p for p in all_files
            if p.suffix.lower() in {".csv", ".xlsx", ".xls", ".json", ".ipynb"}
            and not p.name.lower().endswith("_meta.json")
            and "test" not in p.stem.lower()
        ]
        if data_candidates:
            primary = data_candidates[0]

    paired_test: Optional[Path] = None
    for name in PAIRED_TEST_NAMES:
        cand = by_lower.get(name.lower())
        if cand is not None and cand != primary:
            paired_test = cand
            break

    return primary, paired_test, all_files


def resize_batch_to_28(images: np.ndarray, target_size: int = IMG_SIZE) -> np.ndarray:
    """
    Resize a batch of grayscale images shaped (N, H, W) in [0.0, 1.0] to
    (N, target_size, target_size) float32 using Pillow bilinear interpolation.
    """
    images = np.asarray(images, dtype=np.float32)
    if images.ndim == 2:
        images = images[None, ...]
    n, h, w = images.shape
    if h == target_size and w == target_size:
        return np.clip(images, 0.0, 1.0)

    out = np.empty((n, target_size, target_size), dtype=np.float32)
    for i in range(n):
        pil = Image.fromarray(np.clip(images[i] * 255.0, 0, 255).astype(np.uint8), mode="L")
        pil = pil.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)
        out[i] = np.asarray(pil, dtype=np.float32) / 255.0
    return out


def center_digit_28(img_2d: np.ndarray, fg_threshold: float = 0.08) -> np.ndarray:
    """
    MNIST-style centering pipeline using pure NumPy + Pillow (no SciPy needed):
      1. Crop tightly around foreground stroke pixels.
      2. Resize keeping aspect ratio so the longest side is 20 px.
      3. Place on a 28x28 black canvas and shift by center-of-mass to (14, 14).
    """
    arr = np.clip(np.asarray(img_2d, dtype=np.float32), 0.0, 1.0)
    peak = float(arr.max())
    if peak < 1e-4:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    if peak < 0.99:
        arr = arr / peak

    mask = arr > fg_threshold
    if not mask.any():
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = arr[y0:y1, x0:x1]

    ch, cw = crop.shape
    max_dim = max(ch, cw)
    scale = 20.0 / float(max_dim)
    new_h = max(1, int(round(ch * scale)))
    new_w = max(1, int(round(cw * scale)))

    crop_u8 = np.clip(crop * 255.0, 0, 255).astype(np.uint8)
    crop_pil = Image.fromarray(crop_u8, mode="L").resize(
        (new_w, new_h), resample=Image.Resampling.LANCZOS
    )

    canvas = Image.new("L", (IMG_SIZE, IMG_SIZE), color=0)
    paste_x = (IMG_SIZE - new_w) // 2
    paste_y = (IMG_SIZE - new_h) // 2
    canvas.paste(crop_pil, (paste_x, paste_y))

    canvas_arr = np.asarray(canvas, dtype=np.float32) / 255.0
    total_mass = float(canvas_arr.sum())
    if total_mass > 1e-4:
        grid_y, grid_x = np.indices((IMG_SIZE, IMG_SIZE), dtype=np.float32)
        cy = float((grid_y * canvas_arr).sum() / total_mass)
        cx = float((grid_x * canvas_arr).sum() / total_mass)
        shift_x = (IMG_SIZE - 1) / 2.0 - cx
        shift_y = (IMG_SIZE - 1) / 2.0 - cy
        # Clamp shift so strokes stay well inside the canvas
        shift_x = float(np.clip(shift_x, -6.0, 6.0))
        shift_y = float(np.clip(shift_y, -6.0, 6.0))
        shifted = canvas.transform(
            (IMG_SIZE, IMG_SIZE),
            Image.Transform.AFFINE,
            (1.0, 0.0, -shift_x, 0.0, 1.0, -shift_y),
            resample=Image.Resampling.BILINEAR,
            fillcolor=0,
        )
        out = np.asarray(shifted, dtype=np.float32) / 255.0
    else:
        out = canvas_arr

    max_out = float(out.max())
    if max_out > 0.1:
        out = np.clip(out / max_out, 0.0, 1.0)
    return out.astype(np.float32)


def _is_square_size(n_cols: int) -> Optional[int]:
    if n_cols < 64:
        return None
    side = int(round(float(np.sqrt(n_cols))))
    if side * side == n_cols:
        return side
    return None


def _detect_label_column(df: pd.DataFrame) -> Optional[str]:
    col_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in LABEL_COL_CANDIDATES:
        if cand in col_map:
            return col_map[cand]

    n_cols = df.shape[1]
    if _is_square_size(n_cols - 1) is not None:
        # Check first column, then last column for discrete digits 0..9
        for col in (df.columns[0], df.columns[-1]):
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(vals) == len(df) and len(vals) > 0:
                if np.all(np.isclose(vals, np.round(vals))) and vals.min() >= 0 and vals.max() <= 9:
                    return col
    return None


def parse_digit_dataframe(
    df: pd.DataFrame,
    source_name: str,
    allow_unlabeled: bool = False,
) -> Dict[str, Any]:
    """
    Validate and convert a tabular DataFrame into normalized (N, 28, 28, 1)
    image tensors and integer digit labels (0..9).
    """
    if df is None or df.empty:
        raise ValueError(f"`{source_name}` has no rows.")

    # Drop completely empty unnamed index columns if present
    cleaned_df = df.copy()
    unnamed_drop = [
        c for c in cleaned_df.columns
        if str(c).strip().lower().startswith("unnamed:")
        and cleaned_df[c].isna().all()
    ]
    if unnamed_drop:
        cleaned_df = cleaned_df.drop(columns=unnamed_drop)

    label_col = _detect_label_column(cleaned_df)

    # Also drop common ID column if unlabeled test CSV has image_id / id
    id_col = None
    if label_col is None and allow_unlabeled:
        for c in cleaned_df.columns:
            if str(c).strip().lower() in {"id", "imageid", "image_id", "index"}:
                if _is_square_size(cleaned_df.shape[1] - 1) is not None:
                    id_col = c
                    break

    if label_col is None and not allow_unlabeled:
        if _is_square_size(cleaned_df.shape[1]) is not None:
            raise ValueError(
                f"`{source_name}` looks like an **unlabeled** pixel dataset "
                f"({cleaned_df.shape[0]:,} rows × {cleaned_df.shape[1]} pixel columns) "
                "with no `label` column. Use the **Upload Image & Batch CSV** tab "
                "to run predictions on it, or provide a labeled training CSV "
                "(e.g., `train.csv` with `label` + `pixel0..pixel783`)."
            )
        raise ValueError(
            f"`{source_name}` does not match a handwritten digit dataset format. "
            f"Detected shape: {cleaned_df.shape[0]:,} rows × {cleaned_df.shape[1]} columns. "
            "Expected a `label` column (digits 0–9) plus a square number of pixel "
            "columns (e.g., 784 columns for 28×28 MNIST images, or 64 columns for 8×8)."
        )

    drop_cols = [c for c in (label_col, id_col) if c is not None]
    pixel_df = cleaned_df.drop(columns=drop_cols)
    orig_side = _is_square_size(pixel_df.shape[1])
    if orig_side is None:
        raise ValueError(
            f"`{source_name}` has {pixel_df.shape[1]} feature columns after separating "
            f"the target column `{label_col}`. Expected a perfect square pixel count "
            "(such as 784 for 28×28 or 64 for 8×8)."
        )

    # Convert pixels safely to float32
    pixel_numeric = pixel_df.apply(pd.to_numeric, errors="coerce")
    nan_count = int(pixel_numeric.isna().sum().sum())
    X_flat = pixel_numeric.to_numpy(dtype=np.float32, copy=True)
    if nan_count > 0:
        X_flat = np.nan_to_num(X_flat, nan=0.0, posinf=0.0, neginf=0.0)

    raw_min = float(X_flat.min())
    raw_max = float(X_flat.max())
    if raw_max > 1.0:
        scale_div = 255.0 if raw_max > 16.0 else float(raw_max)
        X_norm = np.clip(X_flat / scale_div, 0.0, 1.0)
        scaling_note = f"Scaled [0, {raw_max:g}] → [0, 1] (÷ {scale_div:g})"
    else:
        X_norm = np.clip(X_flat, 0.0, 1.0)
        scaling_note = "Already normalized in [0, 1]"

    images_orig = X_norm.reshape((-1, orig_side, orig_side))
    images_28 = resize_batch_to_28(images_orig, IMG_SIZE)
    X_28 = images_28[..., None].astype(np.float32)

    y: Optional[np.ndarray] = None
    dropped_bad_labels = 0
    if label_col is not None:
        y_raw = cleaned_df[label_col]
        y_num = pd.to_numeric(y_raw, errors="coerce")
        if y_num.isna().all():
            # Attempt extracting digits from strings like "digit_3"
            extracted = y_raw.astype(str).str.extract(r"(\d+)", expand=False)
            y_num = pd.to_numeric(extracted, errors="coerce")
        valid_mask = y_num.notna() & (y_num >= 0) & (y_num <= 9)
        dropped_bad_labels = int((~valid_mask).sum())
        if valid_mask.sum() == 0:
            raise ValueError(
                f"Target column `{label_col}` in `{source_name}` does not contain valid "
                "digit labels between 0 and 9."
            )
        if dropped_bad_labels > 0:
            keep = valid_mask.to_numpy()
            X_28 = X_28[keep]
            cleaned_df = cleaned_df.loc[valid_mask].reset_index(drop=True)
            y_num = y_num.loc[valid_mask]
        y = np.round(y_num.to_numpy(dtype=np.float32)).astype(np.int64)

    return {
        "X": X_28,
        "y": y,
        "preview_df": cleaned_df.head(100),
        "orig_size": f"{orig_side}×{orig_side}",
        "orig_pixels": int(orig_side * orig_side),
        "total_rows": int(X_28.shape[0]),
        "nan_count": nan_count,
        "dropped_bad_labels": dropped_bad_labels,
        "raw_min": raw_min,
        "raw_max": raw_max,
        "scaling_note": scaling_note,
        "label_col": str(label_col) if label_col is not None else None,
        "source_name": source_name,
    }


def _looks_like_headerless_digit_csv(df: pd.DataFrame) -> bool:
    """Detect MNIST CSV saved without column header names (e.g., '5,0,0,12...')."""
    if df.shape[1] not in (785, 784, 65, 64, 257, 256, 1025, 1024):
        return False
    numeric_headers = 0
    for c in df.columns:
        s = str(c).strip()
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            numeric_headers += 1
    return numeric_headers >= max(df.shape[1] - 2, int(df.shape[1] * 0.9))


@st.cache_data(show_spinner=False)
def load_tabular_bytes(
    data_bytes: bytes,
    filename: str,
    allow_unlabeled: bool = False,
) -> Dict[str, Any]:
    """Read and validate CSV / Excel / JSON bytes into a digit dataset dict."""
    issue = inspect_raw_file(data_bytes, filename)
    if issue is not None:
        raise ValueError(f"{issue['title']} — {issue['message']}")

    ext = Path(filename).suffix.lower()
    bio = io.BytesIO(data_bytes)

    if ext == ".csv":
        df = pd.read_csv(bio, low_memory=False)
        if _looks_like_headerless_digit_csv(df):
            bio.seek(0)
            df = pd.read_csv(bio, header=None, low_memory=False)
            if _is_square_size(df.shape[1] - 1) is not None:
                df.columns = ["label"] + [f"pixel{i}" for i in range(df.shape[1] - 1)]
            else:
                df.columns = [f"pixel{i}" for i in range(df.shape[1])]
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(bio)
    elif ext == ".json":
        text = data_bytes.decode("utf-8-sig")
        obj = json.loads(text)
        if isinstance(obj, dict) and "data" in obj and "target" in obj:
            data_arr = np.asarray(obj["data"], dtype=np.float32)
            target_arr = np.asarray(obj["target"])
            df = pd.DataFrame(data_arr, columns=[f"pixel{i}" for i in range(data_arr.shape[1])])
            df.insert(0, "label", target_arr)
        else:
            df = pd.read_json(io.StringIO(text))
    else:
        raise ValueError(
            f"Unsupported file format `{ext}`. Please provide `.csv`, `.xlsx`, or `.json`."
        )

    return parse_digit_dataframe(df, source_name=filename, allow_unlabeled=allow_unlabeled)


@st.cache_data(show_spinner=False)
def load_official_mnist() -> Dict[str, Any]:
    """Load official 70,000-image MNIST dataset via TensorFlow / Keras."""
    if not TF_AVAILABLE:
        raise RuntimeError(
            "TensorFlow is not installed in this Python environment, so "
            "`keras.datasets.mnist` cannot be called."
        )
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train_f = (x_train.astype(np.float32) / 255.0)[..., None]
    x_test_f = (x_test.astype(np.float32) / 255.0)[..., None]
    y_train_i = y_train.astype(np.int64)
    y_test_i = y_test.astype(np.int64)

    # Preview DataFrame from first 100 training rows
    flat_preview = x_train[:100].reshape(100, -1)
    preview_df = pd.DataFrame(flat_preview, columns=[f"pixel{i}" for i in range(784)])
    preview_df.insert(0, "label", y_train_i[:100])

    return {
        "X": np.concatenate([x_train_f, x_test_f], axis=0),
        "y": np.concatenate([y_train_i, y_test_i], axis=0),
        "X_train_official": x_train_f,
        "y_train_official": y_train_i,
        "X_test_official": x_test_f,
        "y_test_official": y_test_i,
        "preview_df": preview_df,
        "orig_size": "28×28",
        "orig_pixels": 784,
        "total_rows": int(len(y_train_i) + len(y_test_i)),
        "nan_count": 0,
        "dropped_bad_labels": 0,
        "raw_min": 0.0,
        "raw_max": 255.0,
        "scaling_note": "Scaled [0, 255] → [0, 1] (÷ 255)",
        "label_col": "label",
        "source_name": "Official MNIST (Keras: 60k train + 10k test)",
        "is_official_split": True,
    }


@st.cache_data(show_spinner=False)
def load_sklearn_digits_bundle() -> Dict[str, Any]:
    """
    Offline fallback: load Scikit-learn's built-in UCI handwritten digits dataset
    (1,797 genuine 8x8 handwritten digits) and upsample cleanly to 28x28.
    """
    bunch = load_digits()
    raw_imgs = bunch.images.astype(np.float32) / 16.0  # (1797, 8, 8)
    y_all = bunch.target.astype(np.int64)

    resized = resize_batch_to_28(raw_imgs, IMG_SIZE)
    centered = np.stack([center_digit_28(im, fg_threshold=0.05) for im in resized], axis=0)
    X_all = centered[..., None].astype(np.float32)

    preview_u8 = np.clip(centered[:100].reshape(100, -1) * 255.0, 0, 255).astype(np.uint8)
    preview_df = pd.DataFrame(preview_u8, columns=[f"pixel{i}" for i in range(784)])
    preview_df.insert(0, "label", y_all[:100])

    return {
        "X": X_all,
        "y": y_all,
        "preview_df": preview_df,
        "orig_size": "8×8 → 28×28",
        "orig_pixels": 64,
        "total_rows": int(len(y_all)),
        "nan_count": 0,
        "dropped_bad_labels": 0,
        "raw_min": 0.0,
        "raw_max": 16.0,
        "scaling_note": "Scaled [0, 16] → [0, 1], resized & centered to 28×28",
        "label_col": "label",
        "source_name": "Built-in Handwritten Digits (sklearn/UCI, 1,797 samples)",
        "is_fallback": True,
    }


def export_dataset_csv_bytes(
    X: np.ndarray,
    y: np.ndarray,
    max_rows: Optional[int] = None,
    seed: int = 42,
) -> Tuple[bytes, int]:
    """
    Serialize (X, y) to Kaggle-standard CSV format: `label,pixel0,...,pixel783`
    with uint8 pixel values in [0, 255]. Uses stratified sampling when capped.
    """
    n = len(y)
    if max_rows is not None and max_rows < n:
        idx_keep, _ = train_test_split(
            np.arange(n),
            train_size=int(max_rows),
            stratify=y,
            random_state=seed,
        )
        idx_keep = np.sort(idx_keep)
        X_use = X[idx_keep]
        y_use = y[idx_keep]
    else:
        X_use = X
        y_use = y

    flat_u8 = np.clip(np.round(X_use.reshape(len(y_use), -1) * 255.0), 0, 255).astype(np.uint8)
    df_out = pd.DataFrame(flat_u8, columns=[f"pixel{i}" for i in range(flat_u8.shape[1])])
    df_out.insert(0, "label", y_use.astype(np.int64))
    csv_bytes = df_out.to_csv(index=False).encode("utf-8")
    return csv_bytes, int(len(y_use))


# =============================================================================
# Image Preprocessing for Canvas & Uploaded Photos
# =============================================================================


def otsu_threshold(gray_u8: np.ndarray) -> int:
    """Compute Otsu's optimal global threshold using pure NumPy."""
    hist = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    total = float(gray_u8.size)
    if total == 0:
        return 127
    sum_total = float(np.dot(np.arange(256, dtype=np.float64), hist))
    sum_bg = 0.0
    weight_bg = 0.0
    max_var = -1.0
    best_t = 127
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0.0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0.0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > max_var:
            max_var = var_between
            best_t = t
    return int(best_t)


def preprocess_canvas_rgba(
    rgba_data: np.ndarray,
    use_centering: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Convert RGBA array from st_canvas (white ink on black bg) to 28x28 MNIST tensor."""
    if rgba_data is None or rgba_data.size == 0:
        return None, None
    arr = np.asarray(rgba_data)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3].astype(np.float32)
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        if arr.shape[2] == 4:
            alpha = arr[..., 3].astype(np.float32) / 255.0
            gray = gray * alpha
    else:
        gray = arr.astype(np.float32)

    gray_norm = np.clip(gray / 255.0, 0.0, 1.0)
    if float(gray_norm.max()) < 0.05 or float((gray_norm > 0.1).sum()) < 8:
        return None, None

    if use_centering:
        mnist_28 = center_digit_28(gray_norm, fg_threshold=0.08)
    else:
        pil = Image.fromarray(np.clip(gray_norm * 255.0, 0, 255).astype(np.uint8), mode="L")
        pil = pil.resize((IMG_SIZE, IMG_SIZE), resample=Image.Resampling.LANCZOS)
        mnist_28 = np.asarray(pil, dtype=np.float32) / 255.0
    return gray_norm, mnist_28


def preprocess_uploaded_image(
    pil_img: Image.Image,
    invert_mode: str = "auto",
    apply_threshold: bool = True,
    manual_threshold: Optional[int] = None,
    use_centering: bool = True,
    thicken_steps: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Preprocess an uploaded handwritten digit photo/image into MNIST format.
    Handles transparent PNGs, white-on-black images, and dark-ink-on-paper photos.
    """
    # Composite alpha onto white paper if image has transparency
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        # Detect if strokes are predominantly light (transparent white-ink digit)
        alpha_np = np.asarray(rgba.getchannel("A"))
        rgb_np = np.asarray(rgba.convert("RGB"), dtype=np.float32)
        opaque_mask = alpha_np > 30
        if opaque_mask.any():
            mean_stroke = float(rgb_np[opaque_mask].mean())
            bg_color = (0, 0, 0, 255) if mean_stroke > 160 else (255, 255, 255, 255)
        else:
            bg_color = (255, 255, 255, 255)
        bg = Image.new("RGBA", rgba.size, bg_color)
        gray_pil = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray_pil = pil_img.convert("L")

    gray_pil = ImageOps.exif_transpose(gray_pil)
    raw_u8 = np.asarray(gray_pil, dtype=np.uint8)

    # Decide polarity from image borders (robust even when digit fills center)
    border_pixels = np.concatenate([
        raw_u8[0, :],
        raw_u8[-1, :],
        raw_u8[:, 0],
        raw_u8[:, -1],
    ])
    border_median = float(np.median(border_pixels))
    did_invert = False
    if invert_mode == "auto":
        if border_median > 127.0:
            work_u8 = 255 - raw_u8
            did_invert = True
        else:
            work_u8 = raw_u8.copy()
    elif invert_mode == "force_invert":
        work_u8 = 255 - raw_u8
        did_invert = True
    else:
        work_u8 = raw_u8.copy()

    used_thresh: Optional[int] = None
    if apply_threshold:
        # Boost contrast gently before thresholding real-world photos
        work_pil = ImageOps.autocontrast(Image.fromarray(work_u8, mode="L"), cutoff=1)
        work_u8 = np.asarray(work_pil, dtype=np.uint8)
        t = int(manual_threshold) if manual_threshold is not None else otsu_threshold(work_u8)
        used_thresh = t
        # Soft-preserve anti-aliased edges above threshold instead of harsh 1-bit aliasing
        cleaned = np.where(work_u8 >= t, work_u8, 0).astype(np.float32)
        if cleaned.max() > 0:
            # Stretch stroke contrast smoothly to [0, 255]
            cleaned = np.clip((cleaned - t * 0.5) / max(1.0, (255.0 - t * 0.5)) * 255.0, 0, 255)
        work_u8 = cleaned.astype(np.uint8)

    if thicken_steps > 0:
        work_pil = Image.fromarray(work_u8, mode="L")
        for _ in range(thicken_steps):
            work_pil = work_pil.filter(ImageFilter.MaxFilter(3))
        work_u8 = np.asarray(work_pil, dtype=np.uint8)

    work_norm = work_u8.astype(np.float32) / 255.0
    if use_centering:
        mnist_28 = center_digit_28(work_norm, fg_threshold=0.08)
    else:
        pil_small = Image.fromarray(work_u8, mode="L").resize(
            (IMG_SIZE, IMG_SIZE), resample=Image.Resampling.LANCZOS
        )
        mnist_28 = np.asarray(pil_small, dtype=np.float32) / 255.0

    info = {
        "orig_size": f"{raw_u8.shape[1]}×{raw_u8.shape[0]}",
        "border_median": round(border_median, 1),
        "inverted": did_invert,
        "threshold": used_thresh,
        "centered": use_centering,
    }
    return raw_u8.astype(np.float32) / 255.0, work_norm, mnist_28, info


# =============================================================================
# Deep Learning Models (TensorFlow / Keras Functional API + Sklearn Fallback)
# =============================================================================


def build_keras_model(
    architecture: str,
    learning_rate: float = 0.001,
    use_augmentation: bool = True,
) -> Any:
    """
    Build a Keras Functional API model compatible with both Keras 2 & Keras 3
    so intermediate Conv2D feature-map extraction works reliably.
    """
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="input_image")
    x = inputs

    if use_augmentation:
        x = layers.RandomRotation(0.08, fill_mode="constant", fill_value=0.0, name="aug_rot")(x)
        x = layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=0.0, name="aug_shift")(x)
        x = layers.RandomZoom(0.08, fill_mode="constant", fill_value=0.0, name="aug_zoom")(x)

    if architecture == "Deep CNN (Conv2D + BatchNorm + Dropout)":
        x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1_a")(x)
        x = layers.BatchNormalization(name="bn1_a")(x)
        x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1_b")(x)
        x = layers.MaxPooling2D((2, 2), name="pool1")(x)
        x = layers.Dropout(0.25, name="drop1")(x)

        x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2_a")(x)
        x = layers.BatchNormalization(name="bn2_a")(x)
        x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2_b")(x)
        x = layers.MaxPooling2D((2, 2), name="pool2")(x)
        x = layers.Dropout(0.25, name="drop2")(x)

        x = layers.Flatten(name="flatten")(x)
        x = layers.Dense(128, activation="relu", name="dense_128")(x)
        x = layers.BatchNormalization(name="bn_dense")(x)
        x = layers.Dropout(0.4, name="drop_dense")(x)
        outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="digit_output")(x)
        model_name = "HandwrittenDigit_DeepCNN"

    elif architecture == "Compact CNN (Fast CPU)":
        x = layers.Conv2D(16, (3, 3), padding="same", activation="relu", name="conv1")(x)
        x = layers.MaxPooling2D((2, 2), name="pool1")(x)
        x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv2")(x)
        x = layers.MaxPooling2D((2, 2), name="pool2")(x)
        x = layers.Dropout(0.25, name="drop1")(x)
        x = layers.Flatten(name="flatten")(x)
        x = layers.Dense(64, activation="relu", name="dense_64")(x)
        x = layers.Dropout(0.3, name="drop2")(x)
        outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="digit_output")(x)
        model_name = "HandwrittenDigit_CompactCNN"

    else:  # Dense ANN / MLP baseline
        x = layers.Flatten(name="flatten")(x)
        x = layers.Dense(256, activation="relu", name="dense_256")(x)
        x = layers.Dropout(0.3, name="drop1")(x)
        x = layers.Dense(128, activation="relu", name="dense_128")(x)
        x = layers.Dropout(0.2, name="drop2")(x)
        outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="digit_output")(x)
        model_name = "HandwrittenDigit_DenseANN"

    model = keras.Model(inputs=inputs, outputs=outputs, name=model_name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def model_summary_dataframe(model: Any) -> pd.DataFrame:
    """Create a structured layer summary table compatible with Keras 2 & Keras 3."""
    rows = []
    for layer in model.layers:
        out_shape = "—"
        try:
            if hasattr(layer, "output") and layer.output is not None:
                shape_val = layer.output.shape
                out_shape = str(tuple(shape_val))
        except Exception:
            try:
                out_shape = str(layer.output_shape)
            except Exception:
                out_shape = "—"
        rows.append({
            "Layer Name": layer.name,
            "Type": layer.__class__.__name__,
            "Output Shape": out_shape,
            "Parameters": int(layer.count_params()),
        })
    return pd.DataFrame(rows)


def extract_conv_feature_maps(model: Any, image_28: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Extract intermediate Conv2D activation maps for a single (28, 28) image."""
    if not TF_AVAILABLE:
        return []
    conv_layers = [
        layer for layer in model.layers
        if isinstance(layer, layers.Conv2D)
    ]
    if not conv_layers:
        return []
    extractor = keras.Model(
        inputs=model.input,
        outputs=[layer.output for layer in conv_layers],
    )
    inp = image_28.reshape(1, IMG_SIZE, IMG_SIZE, 1).astype(np.float32)
    outputs = extractor(inp, training=False)
    if len(conv_layers) == 1:
        outputs = [outputs]
    result = []
    for layer, feat in zip(conv_layers, outputs):
        result.append((layer.name, np.asarray(feat[0], dtype=np.float32)))
    return result


def predict_probabilities(model: Any, backend: str, X_28: np.ndarray) -> np.ndarray:
    """Unified batched probability prediction for Keras and Sklearn models."""
    X_arr = np.asarray(X_28, dtype=np.float32)
    if X_arr.ndim == 2:
        X_arr = X_arr[None, ..., None]
    elif X_arr.ndim == 3:
        X_arr = X_arr[..., None]

    if backend == "keras":
        probs = model.predict(X_arr, batch_size=256, verbose=0)
        return np.asarray(probs, dtype=np.float32)
    flat = X_arr.reshape(len(X_arr), -1)
    probs_raw = model.predict_proba(flat)
    # Handle edge case where a small subset missed a digit class
    if probs_raw.shape[1] == NUM_CLASSES:
        return np.asarray(probs_raw, dtype=np.float32)
    out = np.zeros((len(X_arr), NUM_CLASSES), dtype=np.float32)
    for col_idx, cls in enumerate(model.classes_):
        if 0 <= int(cls) < NUM_CLASSES:
            out[:, int(cls)] = probs_raw[:, col_idx]
    return out


def compute_evaluation_bundle(
    y_true: np.ndarray,
    probs: np.ndarray,
    test_loss: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute comprehensive multiclass classification metrics."""
    y_pred = np.argmax(probs, axis=1)
    labels = list(range(NUM_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=DIGIT_LABELS,
        output_dict=True,
        zero_division=0,
    )
    if test_loss is None:
        eps = 1e-7
        p_true = np.clip(probs[np.arange(len(y_true)), y_true], eps, 1.0)
        test_loss = float(-np.mean(np.log(p_true)))

    mis_idx = np.where(y_pred != y_true)[0]
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "test_loss": float(test_loss),
        "confusion_matrix": cm,
        "report_dict": report,
        "misclassified_idx": mis_idx,
    }


def save_model_artifacts(
    model: Any,
    backend: str,
    metadata: Dict[str, Any],
) -> Path:
    """Save trained model (.keras or .joblib) plus metadata JSON sidecar."""
    MODEL_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if backend == "keras":
        model.save(str(MODEL_KERAS_PATH))
        return MODEL_KERAS_PATH
    if JOBLIB_AVAILABLE:
        joblib.dump(model, str(MODEL_SKLEARN_PATH))
        return MODEL_SKLEARN_PATH
    raise RuntimeError("`joblib` is not available to save the sklearn model.")


def load_saved_model_artifacts() -> Tuple[Optional[Any], Optional[str], Optional[Dict[str, Any]]]:
    """Load saved model and metadata from disk if present."""
    meta: Optional[Dict[str, Any]] = None
    if MODEL_META_PATH.exists():
        try:
            meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
        except Exception:
            meta = None

    if MODEL_KERAS_PATH.exists() and TF_AVAILABLE:
        model = keras.models.load_model(str(MODEL_KERAS_PATH))
        return model, "keras", meta

    if MODEL_SKLEARN_PATH.exists() and JOBLIB_AVAILABLE:
        model = joblib.load(str(MODEL_SKLEARN_PATH))
        return model, "sklearn", meta

    return None, None, None


# =============================================================================
# Plotting Helpers
# =============================================================================


def render_digit_grid(
    images_28: np.ndarray,
    labels: Optional[np.ndarray] = None,
    preds: Optional[np.ndarray] = None,
    confs: Optional[np.ndarray] = None,
    ncols: int = 8,
    cmap: str = "gray",
    title: str = "",
) -> plt.Figure:
    n = len(images_28)
    nrows = max(1, int(np.ceil(n / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.45, nrows * 1.65))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx >= n:
            continue
        ax.imshow(images_28[idx].squeeze(), cmap=cmap, vmin=0.0, vmax=1.0)
        if preds is not None and labels is not None:
            ok = int(preds[idx]) == int(labels[idx])
            color = "#15803d" if ok else "#dc2626"
            conf_txt = f" ({confs[idx]*100:.0f}%)" if confs is not None else ""
            ax.set_title(f"T:{labels[idx]} P:{preds[idx]}{conf_txt}", fontsize=8.5, color=color)
        elif preds is not None:
            conf_txt = f" ({confs[idx]*100:.0f}%)" if confs is not None else ""
            ax.set_title(f"Pred: {preds[idx]}{conf_txt}", fontsize=8.5)
        elif labels is not None:
            ax.set_title(f"Label: {labels[idx]}", fontsize=8.5)
    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()
    return fig


def render_probability_chart(probs: np.ndarray, pred_digit: int) -> go.Figure:
    colors = ["#0ea5e9" if i == pred_digit else "#94a3b8" for i in range(NUM_CLASSES)]
    fig = go.Figure(
        data=[
            go.Bar(
                x=DIGIT_LABELS,
                y=probs * 100.0,
                marker_color=colors,
                text=[f"{p * 100:.1f}%" for p in probs],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Prediction Confidence by Digit (0–9)",
        xaxis_title="Digit Class",
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 112]),
        margin=dict(t=42, b=36, l=42, r=16),
        height=310,
    )
    return fig


def show_prediction_result(probs: np.ndarray, label_hint: str = "Predicted Digit") -> None:
    pred = int(np.argmax(probs))
    conf = float(probs[pred]) * 100.0
    top3_idx = np.argsort(probs)[::-1][:3]

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(
            f"""
            <div class="pred-card">
                <div style="font-size:0.85rem;font-weight:600;opacity:0.8;">
                    {html.escape(label_hint)}
                </div>
                <div class="pred-digit">{pred}</div>
                <div class="pred-conf">Confidence: {conf:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Top-3 Predictions:")
        for rank, d in enumerate(top3_idx, start=1):
            st.write(f"**#{rank}: Digit {int(d)}** — `{probs[d] * 100:.2f}%`")
    with c2:
        fig_p = render_probability_chart(probs, pred)
        st.plotly_chart(fig_p, width="stretch")


# =============================================================================
# Streamlit App Layout
# =============================================================================


def init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "model": None,
        "model_backend": None,
        "model_meta": None,
        "history": None,
        "eval_bundle": None,
        "test_X": None,
        "test_y": None,
        "sample_test_idx": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def main() -> None:
    st.set_page_config(
        page_title="Handwritten Digit Recognition | DL Project",
        page_icon="✍️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Header banner
    tf_badge = f"TensorFlow {TF_VERSION}" if TF_AVAILABLE else "Sklearn Neural Net Fallback"
    st.markdown(
        f"""
        <div class="hdr-hero">
            <div>
                <span class="hdr-badge">Topic No. 6 • Deep Learning</span>
                <span class="hdr-badge">{html.escape(tf_badge)}</span>
                <span class="hdr-badge">28×28 Grayscale CNN</span>
            </div>
            <h1>Handwritten Digit Recognition System</h1>
            <p>End-to-end Deep Learning application for validating MNIST-style datasets,
            training Convolutional Neural Networks, evaluating errors, and classifying
            live drawn or uploaded digits (0–9).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not TF_AVAILABLE:
        st.warning(
            "**TensorFlow is not installed in the current Python environment** "
            f"(`{TF_IMPORT_ERROR or 'import tensorflow failed'}`). "
            "For the full TensorFlow / Keras CNN, use **Python 3.10–3.13** and run "
            "`pip install -r requirements.txt`. Until then, you can still explore datasets "
            "and train the built-in **Scikit-learn MLP Neural Network fallback**."
        )

    # =========================================================================
    # Sidebar: Dataset Connection & Validation
    # =========================================================================
    local_primary, local_test, local_all_files = find_local_dataset_files()

    with st.sidebar:
        st.header("1. Dataset Connection")
        source_options = [
            "Local Project Folder (Auto-detect)",
            "Upload Dataset (.csv / .xlsx / .json)",
            "Official MNIST (TensorFlow / Keras)",
            "Built-in Handwritten Digits (Offline Fallback)",
        ]
        # Smart default: local if valid CSV exists, else Official MNIST (if TF) else fallback
        default_idx = 0
        if local_primary is None:
            default_idx = 2 if TF_AVAILABLE else 3
        source_choice = st.radio(
            "Select dataset source",
            options=source_options,
            index=default_idx,
            help="Automatically detects and validates Dataset.csv / mnist_train.csv / train.csv in this folder.",
        )

        dataset_bundle: Optional[Dict[str, Any]] = None
        dataset_issue: Optional[Dict[str, Any]] = None
        dataset_error: Optional[str] = None

        if source_choice == source_options[0]:
            if local_primary is None:
                dataset_error = (
                    f"No dataset file found in `{APP_DIR}`. Place `Dataset.csv`, "
                    "`mnist_train.csv`, or `train.csv` in this folder, or switch to "
                    "**Official MNIST (Keras)** / **Built-in Handwritten Digits**."
                )
            else:
                st.caption(f"Detected file: `{local_primary.name}`")
                raw_bytes = local_primary.read_bytes()
                issue = inspect_raw_file(raw_bytes, local_primary.name)
                if issue is not None:
                    dataset_issue = issue
                    dataset_error = f"{issue['title']} — {issue['message']}"
                else:
                    try:
                        with st.spinner(f"Validating & loading `{local_primary.name}`..."):
                            dataset_bundle = load_tabular_bytes(
                                raw_bytes, local_primary.name, allow_unlabeled=False
                            )
                        if local_test is not None:
                            try:
                                test_bytes = local_test.read_bytes()
                                test_bundle = load_tabular_bytes(
                                    test_bytes, local_test.name, allow_unlabeled=False
                                )
                                dataset_bundle = dict(dataset_bundle)
                                dataset_bundle["X_train_official"] = dataset_bundle["X"]
                                dataset_bundle["y_train_official"] = dataset_bundle["y"]
                                dataset_bundle["X_test_official"] = test_bundle["X"]
                                dataset_bundle["y_test_official"] = test_bundle["y"]
                                dataset_bundle["is_official_split"] = True
                                st.caption(f"Paired test file: `{local_test.name}`")
                            except Exception:
                                st.caption(f"Note: `{local_test.name}` is unlabeled (use Batch CSV tab).")
                    except Exception as exc:
                        dataset_error = str(exc)

        elif source_choice == source_options[1]:
            uploaded = st.file_uploader(
                "Upload digit dataset",
                type=["csv", "xlsx", "xls", "json", "ipynb"],
                help="Accepts labeled MNIST-style CSV/XLSX/JSON (`label` + 784 pixel columns).",
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                issue = inspect_raw_file(raw_bytes, uploaded.name)
                if issue is not None:
                    dataset_issue = issue
                    dataset_error = f"{issue['title']} — {issue['message']}"
                else:
                    try:
                        with st.spinner(f"Parsing `{uploaded.name}`..."):
                            dataset_bundle = load_tabular_bytes(
                                raw_bytes, uploaded.name, allow_unlabeled=False
                            )
                    except Exception as exc:
                        dataset_error = str(exc)
            else:
                st.info("Upload a labeled `.csv`, `.xlsx`, or `.json` digit dataset above.")

        elif source_choice == source_options[2]:
            if not TF_AVAILABLE:
                dataset_error = (
                    "TensorFlow is required to download Official MNIST via Keras. "
                    "Switch to **Built-in Handwritten Digits (Offline Fallback)** or install TensorFlow."
                )
            else:
                try:
                    with st.spinner("Loading Official MNIST (60,000 train + 10,000 test)..."):
                        dataset_bundle = load_official_mnist()
                except Exception as exc:
                    dataset_error = (
                        f"Could not download Official MNIST ({exc}). "
                        "If offline, switch to **Built-in Handwritten Digits (Offline Fallback)**."
                    )

        else:
            with st.spinner("Loading built-in handwritten digits (1,797 samples)..."):
                dataset_bundle = load_sklearn_digits_bundle()

        st.divider()
        st.header("2. Saved Model")
        has_saved = (MODEL_KERAS_PATH.exists() and TF_AVAILABLE) or (
            MODEL_SKLEARN_PATH.exists() and JOBLIB_AVAILABLE
        )
        if has_saved:
            if st.button("Load Saved Model from Disk", width="stretch"):
                try:
                    m, bk, meta = load_saved_model_artifacts()
                    if m is not None:
                        st.session_state["model"] = m
                        st.session_state["model_backend"] = bk
                        st.session_state["model_meta"] = meta or {}
                        st.session_state["history"] = (meta or {}).get("history")
                        st.success(f"Loaded `{bk}` model successfully!")
                except Exception as exc:
                    st.error(f"Failed to load saved model: {exc}")
        else:
            st.caption("No saved model found yet. Train one in the **Train DL Model** tab.")

        if st.session_state["model"] is not None:
            meta_info = st.session_state["model_meta"] or {}
            st.success(
                f"Active Model: **{meta_info.get('architecture', st.session_state['model_backend'])}**"
            )
            if "test_accuracy" in meta_info:
                st.metric("Last Test Accuracy", f"{meta_info['test_accuracy'] * 100:.2f}%")

    # =========================================================================
    # Top Validation Alerts (especially if Dataset.csv.ipynb detected!)
    # =========================================================================
    if dataset_issue is not None:
        st.error(f"**Dataset Validation Failed:** {dataset_issue['title']}")
        st.markdown(dataset_issue["message"])
        if dataset_issue["details"]:
            st.table(
                pd.DataFrame(
                    [{"Property": k, "Detected Value": str(v)} for k, v in dataset_issue["details"].items()]
                )
            )
        st.info(
            "**How to fix this quickly:**\n"
            "1. Select **Official MNIST (TensorFlow / Keras)** in the left sidebar to load the real "
            "70,000-image MNIST dataset and click **Save as `Dataset.csv`** in the Dataset Explorer tab, **or**\n"
            "2. Download the real `train.csv` from Kaggle's *Digit Recognizer* competition "
            "(under the **Data** tab — NOT the Code/Notebooks tab) and place it in this folder as `Dataset.csv`, **or**\n"
            "3. Use **Built-in Handwritten Digits (Offline Fallback)** to run immediately offline."
        )
    elif dataset_error is not None and source_choice != source_options[1]:
        st.warning(dataset_error)

    # Top-level KPI strip when dataset is loaded
    if dataset_bundle is not None:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Dataset Rows", f"{dataset_bundle['total_rows']:,}")
        k2.metric("Image Resolution", dataset_bundle["orig_size"])
        k3.metric("Model Input", "28×28×1")
        k4.metric("Digit Classes", str(len(np.unique(dataset_bundle["y"]))))
        k5.metric("Missing Pixels", f"{dataset_bundle['nan_count']:,}")

    # =========================================================================
    # Main Navigation Tabs
    # =========================================================================
    tab_data, tab_train, tab_eval, tab_draw, tab_upload, tab_guide = st.tabs([
        "📊 Dataset Explorer",
        "🧠 Train DL Model",
        "📈 Evaluation & Metrics",
        "✍️ Draw & Predict",
        "🖼️ Upload Image & Batch CSV",
        "📘 Project Guide & Submission",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: Dataset Explorer
    # -------------------------------------------------------------------------
    with tab_data:
        if dataset_bundle is None:
            st.info(
                "No valid dataset is connected yet. Choose **Official MNIST (Keras)**, "
                "**Built-in Handwritten Digits**, or upload a valid `.csv` / `.xlsx` / `.json` "
                "file from the sidebar."
            )
        else:
            st.subheader(f"Connected Dataset: `{dataset_bundle['source_name']}`")
            if dataset_bundle.get("is_fallback"):
                st.caption(
                    "ℹ️ Offline fallback active: Scikit-learn's 1,797 real handwritten digits "
                    "(UCI 8×8 images resized & centered to 28×28). For full 70,000-image MNIST, "
                    "select **Official MNIST (TensorFlow / Keras)** or connect `train.csv`."
                )
            st.caption(
                f"Scaling: **{dataset_bundle['scaling_note']}** • "
                f"Raw Range: `[{dataset_bundle['raw_min']:g}, {dataset_bundle['raw_max']:g}]` • "
                f"Target Column: `{dataset_bundle['label_col']}` • "
                f"Dropped Invalid Label Rows: `{dataset_bundle['dropped_bad_labels']}`"
            )

            X_all = dataset_bundle["X"]
            y_all = dataset_bundle["y"]

            col_dist, col_avg = st.columns([1.15, 1.0])
            with col_dist:
                counts = np.bincount(y_all, minlength=NUM_CLASSES)
                dist_df = pd.DataFrame({
                    "Digit": DIGIT_LABELS,
                    "Count": counts,
                    "Share (%)": np.round(counts / max(1, len(y_all)) * 100.0, 2),
                })
                fig_dist = px.bar(
                    dist_df,
                    x="Digit",
                    y="Count",
                    text="Share (%)",
                    color="Count",
                    color_continuous_scale="Blues",
                    title="Class Distribution (Digits 0–9)",
                )
                fig_dist.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_dist.update_layout(showlegend=False, height=360, margin=dict(t=46, b=36))
                st.plotly_chart(fig_dist, width="stretch")

            with col_avg:
                st.markdown("**Mean Prototype Image per Digit (0–9)**")
                means = []
                for d in range(NUM_CLASSES):
                    mask = y_all == d
                    if mask.any():
                        means.append(X_all[mask].mean(axis=0).squeeze())
                    else:
                        means.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32))
                fig_avg = render_digit_grid(
                    np.stack(means, axis=0),
                    labels=np.arange(NUM_CLASSES),
                    ncols=5,
                    cmap="magma",
                )
                st.pyplot(fig_avg, width="stretch")
                plt.close(fig_avg)

            st.divider()
            st.subheader("Visual Sample Gallery")
            g1, g2, g3 = st.columns([1, 1, 1])
            with g1:
                filter_opt = st.selectbox(
                    "Filter by digit",
                    options=["All Digits"] + DIGIT_LABELS,
                    index=0,
                )
            with g2:
                n_show = st.slider("Number of samples to display", 8, 32, 16, step=8)
            with g3:
                cmap_choice = st.selectbox("Colormap", ["gray", "viridis", "inferno"], index=0)

            if filter_opt == "All Digits":
                pool = np.arange(len(y_all))
            else:
                pool = np.where(y_all == int(filter_opt))[0]

            rng = np.random.default_rng(seed=42 if "gal_seed" not in st.session_state else st.session_state["gal_seed"])
            if st.button("Shuffle Sample Digits"):
                st.session_state["gal_seed"] = int(np.random.randint(0, 100_000))
                rng = np.random.default_rng(st.session_state["gal_seed"])

            if len(pool) > 0:
                pick_n = min(n_show, len(pool))
                chosen = rng.choice(pool, size=pick_n, replace=False)
                fig_samples = render_digit_grid(
                    X_all[chosen], labels=y_all[chosen], ncols=8, cmap=cmap_choice
                )
                st.pyplot(fig_samples, width="stretch")
                plt.close(fig_samples)
            else:
                st.warning(f"No samples found for digit `{filter_opt}`.")

            st.divider()
            st.subheader("Raw Tabular Preview (First 100 Rows)")
            preview = dataset_bundle["preview_df"]
            # Display first 25 pixel columns so browser stays snappy
            show_cols = list(preview.columns[:26])
            st.caption(
                f"Showing {len(show_cols)} of {preview.shape[1]} columns "
                "(label + first 25 pixel features)."
            )
            st.dataframe(preview[show_cols], width="stretch", height=250)

            st.divider()
            st.subheader("Export Connected Dataset as `Dataset.csv` (For Submission / GitHub)")
            st.caption(
                "GitHub's web uploader accepts files up to **25 MB**. A 10,000-row stratified "
                "MNIST CSV is ~18 MB (fits comfortably on GitHub web upload), while 60,000 rows is ~109 MB."
            )
            max_export = len(y_all)
            export_choices = [n for n in [1797, 5000, 10000, 20000, 42000] if n < max_export]
            export_labels = [f"{n:,} rows (stratified)" for n in export_choices] + [
                f"Full dataset ({max_export:,} rows)"
            ]
            chosen_export = st.selectbox("Rows to export", options=export_labels, index=min(2, len(export_labels) - 1))
            export_cap = None if chosen_export.startswith("Full") else int(
                chosen_export.split()[0].replace(",", "")
            )

            e1, e2 = st.columns(2)
            with e1:
                if st.button("Save `Dataset.csv` into Project Folder", type="primary", width="stretch"):
                    with st.spinner("Generating Dataset.csv..."):
                        csv_bytes, saved_n = export_dataset_csv_bytes(X_all, y_all, max_rows=export_cap)
                        out_path = APP_DIR / "Dataset.csv"
                        out_path.write_bytes(csv_bytes)
                    mb = len(csv_bytes) / (1024 * 1024)
                    st.success(f"Saved `{out_path.name}` ({saved_n:,} rows, {mb:.2f} MB) in `{APP_DIR}`!")
            with e2:
                if st.button("Prepare Browser Download", width="stretch"):
                    with st.spinner("Preparing CSV bytes..."):
                        csv_bytes, saved_n = export_dataset_csv_bytes(X_all, y_all, max_rows=export_cap)
                        st.session_state["export_csv_bytes"] = csv_bytes
                        st.session_state["export_csv_info"] = (
                            f"{saved_n:,} rows • {len(csv_bytes)/(1024*1024):.2f} MB"
                        )
                if "export_csv_bytes" in st.session_state:
                    st.download_button(
                        label=f"Download Dataset.csv ({st.session_state['export_csv_info']})",
                        data=st.session_state["export_csv_bytes"],
                        file_name="Dataset.csv",
                        mime="text/csv",
                        width="stretch",
                    )

    # -------------------------------------------------------------------------
    # TAB 2: Train DL Model
    # -------------------------------------------------------------------------
    with tab_train:
        st.subheader("Configure & Train Deep Learning Model")
        if dataset_bundle is None:
            st.info("Connect a valid dataset in the sidebar before training.")
        else:
            X_all = dataset_bundle["X"]
            y_all = dataset_bundle["y"]
            total_n = len(y_all)

            arch_options = []
            if TF_AVAILABLE:
                arch_options.extend([
                    "Deep CNN (Conv2D + BatchNorm + Dropout)",
                    "Compact CNN (Fast CPU)",
                    "Dense ANN / MLP (Keras)",
                ])
            arch_options.append("MLP Neural Network (Scikit-learn Fallback)")

            c1, c2, c3 = st.columns(3)
            with c1:
                arch = st.selectbox("Model Architecture", options=arch_options, index=0)
                test_split_pct = st.slider("Test Split (%)", 10, 30, 20, step=5)
            with c2:
                epochs = st.slider("Training Epochs", 1, 30, 8 if total_n <= 20000 else 5)
                batch_size = st.selectbox("Batch Size", [32, 64, 128, 256], index=1)
            with c3:
                learning_rate = st.select_slider(
                    "Learning Rate (Adam)",
                    options=[0.0001, 0.0005, 0.001, 0.002, 0.005],
                    value=0.001,
                )
                random_seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42)

            c4, c5, c6 = st.columns(3)
            with c4:
                use_aug = st.checkbox(
                    "Data Augmentation (Rotation, Shift, Zoom)",
                    value=True,
                    disabled=(not TF_AVAILABLE or "Scikit-learn" in arch),
                    help="Improves generalization on drawn/rotated digits.",
                )
            with c5:
                max_train_default = min(total_n, 20000 if total_n > 25000 else total_n)
                use_limit = st.checkbox(
                    "Cap training samples (faster CPU training)",
                    value=(total_n > 25000),
                )
                if use_limit and total_n > 500:
                    max_samples = st.slider(
                        "Max total samples to use",
                        min_value=min(1000, total_n),
                        max_value=total_n,
                        value=max_train_default,
                        step=500 if total_n >= 2000 else 100,
                    )
                else:
                    max_samples = total_n
            with c6:
                val_split = st.slider("Validation Split (%)", 10, 25, 15, step=5)
                auto_save = st.checkbox("Auto-save trained model to disk", value=True)

            # Architecture Preview (when TensorFlow is active)
            if TF_AVAILABLE and "Scikit-learn" not in arch:
                with st.expander("Preview Model Architecture Layers & Parameter Count"):
                    if st.checkbox("Show layer-by-layer Keras summary", value=False):
                        preview_m = build_keras_model(arch, learning_rate, use_aug)
                        st.dataframe(model_summary_dataframe(preview_m), width="stretch")
                        st.caption(
                            f"Total trainable + non-trainable parameters: **{preview_m.count_params():,}**"
                        )
                        del preview_m

            if st.button("🚀 Train Model", type="primary", width="stretch"):
                # Prepare reproducible train/test split
                if (
                    dataset_bundle.get("is_official_split")
                    and max_samples == total_n
                ):
                    X_train = dataset_bundle["X_train_official"]
                    y_train = dataset_bundle["y_train_official"]
                    X_test = dataset_bundle["X_test_official"]
                    y_test = dataset_bundle["y_test_official"]
                else:
                    if max_samples < total_n:
                        idx_sub, _ = train_test_split(
                            np.arange(total_n),
                            train_size=int(max_samples),
                            stratify=y_all,
                            random_state=int(random_seed),
                        )
                        X_work, y_work = X_all[idx_sub], y_all[idx_sub]
                    else:
                        X_work, y_work = X_all, y_all
                    X_train, X_test, y_train, y_test = train_test_split(
                        X_work,
                        y_work,
                        test_size=test_split_pct / 100.0,
                        stratify=y_work,
                        random_state=int(random_seed),
                    )

                progress_bar = st.progress(0, text="Initializing training...")
                status_box = st.empty()

                if "Scikit-learn" not in arch and TF_AVAILABLE:
                    keras.utils.set_random_seed(int(random_seed))
                    model = build_keras_model(
                        architecture=arch,
                        learning_rate=float(learning_rate),
                        use_augmentation=bool(use_aug),
                    )

                    class StreamlitEpochCallback(keras.callbacks.Callback):
                        def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
                            logs = logs or {}
                            pct = int(((epoch + 1) / epochs) * 100)
                            progress_bar.progress(
                                pct,
                                text=f"Epoch {epoch + 1}/{epochs} completed",
                            )
                            status_box.info(
                                f"**Epoch {epoch + 1}/{epochs}** — "
                                f"Train Acc: `{logs.get('accuracy', 0.0)*100:.2f}%` | "
                                f"Val Acc: `{logs.get('val_accuracy', 0.0)*100:.2f}%` | "
                                f"Train Loss: `{logs.get('loss', 0.0):.4f}` | "
                                f"Val Loss: `{logs.get('val_loss', 0.0):.4f}`"
                            )

                    t0 = dt.datetime.now()
                    hist_obj = model.fit(
                        X_train,
                        y_train,
                        epochs=int(epochs),
                        batch_size=int(batch_size),
                        validation_split=val_split / 100.0,
                        callbacks=[StreamlitEpochCallback()],
                        verbose=0,
                    )
                    elapsed_s = (dt.datetime.now() - t0).total_seconds()
                    history = {k: [float(v) for v in vals] for k, vals in hist_obj.history.items()}

                    test_loss_val, _ = model.evaluate(X_test, y_test, batch_size=256, verbose=0)
                    probs = predict_probabilities(model, "keras", X_test)
                    backend_used = "keras"
                    eval_bundle = compute_evaluation_bundle(y_test, probs, test_loss=float(test_loss_val))
                    summary_rows = model_summary_dataframe(model).to_dict(orient="records")
                    param_count = int(model.count_params())

                else:
                    # Scikit-learn MLP Neural Network fallback
                    t0 = dt.datetime.now()
                    X_tr_f = X_train.reshape(len(X_train), -1)
                    X_te_f = X_test.reshape(len(X_test), -1)
                    progress_bar.progress(25, text="Training Scikit-learn MLP Neural Network...")
                    model = MLPClassifier(
                        hidden_layer_sizes=(256, 128),
                        activation="relu",
                        solver="adam",
                        learning_rate_init=float(learning_rate),
                        batch_size=min(int(batch_size), len(X_tr_f)),
                        max_iter=max(10, int(epochs) * 4),
                        early_stopping=True,
                        validation_fraction=val_split / 100.0,
                        random_state=int(random_seed),
                    )
                    model.fit(X_tr_f, y_train)
                    elapsed_s = (dt.datetime.now() - t0).total_seconds()
                    progress_bar.progress(100, text="Training completed!")
                    probs = predict_probabilities(model, "sklearn", X_test)
                    backend_used = "sklearn"
                    eval_bundle = compute_evaluation_bundle(y_test, probs, test_loss=None)
                    loss_curve = [float(x) for x in getattr(model, "loss_curve_", [])]
                    val_scores = [float(x) for x in getattr(model, "validation_scores_", [])]
                    history = {
                        "loss": loss_curve,
                        "val_accuracy": val_scores,
                    }
                    summary_rows = []
                    param_count = int(sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_))
                    status_box.info(
                        f"**Completed in {elapsed_s:.1f}s** — Test Accuracy: `{eval_bundle['accuracy']*100:.2f}%`"
                    )

                meta = {
                    "architecture": arch,
                    "backend": backend_used,
                    "dataset_source": dataset_bundle["source_name"],
                    "train_samples": int(len(y_train)),
                    "test_samples": int(len(y_test)),
                    "epochs_requested": int(epochs),
                    "batch_size": int(batch_size),
                    "learning_rate": float(learning_rate),
                    "data_augmentation": bool(use_aug and backend_used == "keras"),
                    "training_seconds": round(elapsed_s, 2),
                    "parameters": param_count,
                    "test_accuracy": round(eval_bundle["accuracy"], 5),
                    "macro_f1": round(eval_bundle["macro_f1"], 5),
                    "test_loss": round(eval_bundle["test_loss"], 5),
                    "history": history,
                    "summary_rows": summary_rows,
                    "trained_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }

                st.session_state["model"] = model
                st.session_state["model_backend"] = backend_used
                st.session_state["model_meta"] = meta
                st.session_state["history"] = history
                st.session_state["eval_bundle"] = eval_bundle
                st.session_state["test_X"] = X_test
                st.session_state["test_y"] = y_test
                st.session_state["sample_test_idx"] = 0

                if auto_save:
                    try:
                        saved_path = save_model_artifacts(model, backend_used, meta)
                        st.toast(f"Model saved to {saved_path.name}")
                    except Exception as exc:
                        st.warning(f"Trained successfully, but could not auto-save: {exc}")

                st.success(
                    f"Training finished in **{elapsed_s:.1f}s**! "
                    f"Test Accuracy: **{eval_bundle['accuracy'] * 100:.2f}%** | "
                    f"Macro F1: **{eval_bundle['macro_f1'] * 100:.2f}%** | "
                    f"Errors: **{len(eval_bundle['misclassified_idx']):,} / {len(y_test):,}**"
                )

            # Show current model summary & download
            if st.session_state["model"] is not None:
                meta_cur = st.session_state["model_meta"] or {}
                st.divider()
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Train Samples", f"{meta_cur.get('train_samples', '—'):,}" if isinstance(meta_cur.get("train_samples"), int) else "—")
                m2.metric("Parameters", f"{meta_cur.get('parameters', 0):,}")
                m3.metric("Test Accuracy", f"{meta_cur.get('test_accuracy', 0.0)*100:.2f}%")
                m4.metric("Train Time", f"{meta_cur.get('training_seconds', 0.0):.1f}s")

                if st.session_state["model_backend"] == "keras" and MODEL_KERAS_PATH.exists():
                    st.download_button(
                        label="Download Trained Model (`digit_cnn_model.keras`)",
                        data=MODEL_KERAS_PATH.read_bytes(),
                        file_name="digit_cnn_model.keras",
                        mime="application/octet-stream",
                    )

    # -------------------------------------------------------------------------
    # TAB 3: Evaluation & Metrics
    # -------------------------------------------------------------------------
    with tab_eval:
        st.subheader("Model Evaluation, Error Analysis & CNN Feature Maps")
        eval_b = st.session_state["eval_bundle"]
        model_cur = st.session_state["model"]
        backend_cur = st.session_state["model_backend"]

        if model_cur is None:
            st.info("Train a model in the **Train DL Model** tab (or load a saved model) to view metrics.")
        elif eval_b is None and dataset_bundle is not None:
            st.info(
                "A saved model is loaded! Click below to evaluate it on the currently connected dataset."
            )
            if st.button("Run Evaluation on Connected Dataset", type="primary"):
                X_eval = dataset_bundle.get("X_test_official", dataset_bundle["X"])
                y_eval = dataset_bundle.get("y_test_official", dataset_bundle["y"])
                with st.spinner("Evaluating model..."):
                    probs_eval = predict_probabilities(model_cur, backend_cur, X_eval)
                    st.session_state["eval_bundle"] = compute_evaluation_bundle(y_eval, probs_eval)
                    st.session_state["test_X"] = X_eval
                    st.session_state["test_y"] = y_eval
                    st.rerun()
        elif eval_b is not None:
            e1, e2, e3, e4, e5, e6 = st.columns(6)
            e1.metric("Test Accuracy", f"{eval_b['accuracy']*100:.2f}%")
            e2.metric("Macro F1", f"{eval_b['macro_f1']*100:.2f}%")
            e3.metric("Macro Precision", f"{eval_b['macro_precision']*100:.2f}%")
            e4.metric("Macro Recall", f"{eval_b['macro_recall']*100:.2f}%")
            e5.metric("Test Loss", f"{eval_b['test_loss']:.4f}")
            e6.metric("Misclassified", f"{len(eval_b['misclassified_idx']):,}")

            # Training History Curves
            hist = st.session_state["history"]
            if hist:
                st.divider()
                hc1, hc2 = st.columns(2)
                with hc1:
                    if "accuracy" in hist or "val_accuracy" in hist:
                        fig_acc = go.Figure()
                        if "accuracy" in hist:
                            ep = list(range(1, len(hist["accuracy"]) + 1))
                            fig_acc.add_trace(go.Scatter(
                                x=ep, y=[v * 100 for v in hist["accuracy"]],
                                mode="lines+markers", name="Train Accuracy",
                            ))
                        if "val_accuracy" in hist:
                            ep_v = list(range(1, len(hist["val_accuracy"]) + 1))
                            fig_acc.add_trace(go.Scatter(
                                x=ep_v, y=[v * 100 for v in hist["val_accuracy"]],
                                mode="lines+markers", name="Val Accuracy",
                            ))
                        fig_acc.update_layout(
                            title="Accuracy Curve (%)",
                            xaxis_title="Epoch / Iteration",
                            yaxis_title="Accuracy (%)",
                            height=330,
                            margin=dict(t=42, b=36),
                        )
                        st.plotly_chart(fig_acc, width="stretch")
                with hc2:
                    if "loss" in hist or "val_loss" in hist:
                        fig_loss = go.Figure()
                        if "loss" in hist:
                            ep = list(range(1, len(hist["loss"]) + 1))
                            fig_loss.add_trace(go.Scatter(
                                x=ep, y=hist["loss"],
                                mode="lines+markers", name="Train Loss",
                            ))
                        if "val_loss" in hist:
                            ep_v = list(range(1, len(hist["val_loss"]) + 1))
                            fig_loss.add_trace(go.Scatter(
                                x=ep_v, y=hist["val_loss"],
                                mode="lines+markers", name="Val Loss",
                            ))
                        fig_loss.update_layout(
                            title="Loss Curve",
                            xaxis_title="Epoch / Iteration",
                            yaxis_title="Loss",
                            height=330,
                            margin=dict(t=42, b=36),
                        )
                        st.plotly_chart(fig_loss, width="stretch")

            st.divider()
            cm_col, rep_col = st.columns([1.05, 1.0])
            with cm_col:
                norm_cm = st.checkbox("Show normalized confusion matrix (%)", value=False)
                cm = eval_b["confusion_matrix"]
                fig_cm, ax_cm = plt.subplots(figsize=(6.4, 5.2))
                if norm_cm:
                    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
                    cm_plot = (cm / row_sums) * 100.0
                    fmt = ".1f"
                    title_cm = "Confusion Matrix (Row %)"
                else:
                    cm_plot = cm
                    fmt = "d"
                    title_cm = "Confusion Matrix (Counts)"
                sns.heatmap(
                    cm_plot,
                    annot=True,
                    fmt=fmt,
                    cmap="Blues",
                    xticklabels=DIGIT_LABELS,
                    yticklabels=DIGIT_LABELS,
                    cbar=False,
                    ax=ax_cm,
                )
                ax_cm.set_xlabel("Predicted Digit")
                ax_cm.set_ylabel("True Digit")
                ax_cm.set_title(title_cm, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig_cm, width="stretch")
                plt.close(fig_cm)

            with rep_col:
                rep_rows = []
                for d in DIGIT_LABELS:
                    item = eval_b["report_dict"].get(d, {})
                    rep_rows.append({
                        "Digit": d,
                        "Precision": round(float(item.get("precision", 0.0)), 4),
                        "Recall": round(float(item.get("recall", 0.0)), 4),
                        "F1-Score": round(float(item.get("f1-score", 0.0)), 4),
                        "Support": int(item.get("support", 0)),
                    })
                rep_df = pd.DataFrame(rep_rows)
                fig_cls = go.Figure()
                for metric_name in ("Precision", "Recall", "F1-Score"):
                    fig_cls.add_trace(go.Bar(
                        x=rep_df["Digit"], y=rep_df[metric_name] * 100.0, name=metric_name
                    ))
                fig_cls.update_layout(
                    barmode="group",
                    title="Per-Class Metrics (0–9)",
                    xaxis_title="Digit",
                    yaxis_title="Score (%)",
                    yaxis=dict(range=[0, 105]),
                    height=310,
                    margin=dict(t=42, b=36),
                )
                st.plotly_chart(fig_cls, width="stretch")
                st.dataframe(rep_df, width="stretch", height=230)

            # Error Analysis Gallery
            st.divider()
            st.subheader("Misclassified Digits (Error Analysis)")
            mis_idx = eval_b["misclassified_idx"]
            test_X = st.session_state["test_X"]
            if len(mis_idx) == 0:
                st.success("Zero misclassifications on the test set!")
            elif test_X is not None:
                n_err = min(16, len(mis_idx))
                show_idx = mis_idx[:n_err]
                confs = eval_b["probs"].max(axis=1)[show_idx]
                fig_err = render_digit_grid(
                    test_X[show_idx],
                    labels=eval_b["y_true"][show_idx],
                    preds=eval_b["y_pred"][show_idx],
                    confs=confs,
                    ncols=8,
                    cmap="gray",
                )
                st.pyplot(fig_err, width="stretch")
                plt.close(fig_err)

            # CNN Feature Map Visualizer
            if backend_cur == "keras" and TF_AVAILABLE and test_X is not None:
                conv_names = [l.name for l in model_cur.layers if isinstance(l, layers.Conv2D)]
                if conv_names:
                    st.divider()
                    st.subheader("Inside the CNN: Conv2D Feature Map Activations")
                    fm_idx = st.slider("Select test image index", 0, len(test_X) - 1, 0)
                    img_sel = test_X[fm_idx].squeeze()
                    fmaps = extract_conv_feature_maps(model_cur, img_sel)
                    if fmaps:
                        layer_pick = st.selectbox(
                            "Select Conv2D layer to visualize",
                            options=[name for name, _ in fmaps],
                            index=0,
                        )
                        chosen_feat = dict(fmaps)[layer_pick]
                        fc1, fc2 = st.columns([1, 3.2])
                        with fc1:
                            st.caption(f"Input image (True: {eval_b['y_true'][fm_idx]}, Pred: {eval_b['y_pred'][fm_idx]})")
                            st.image(np.clip(img_sel, 0.0, 1.0), width=160)
                        with fc2:
                            n_filters = min(16, chosen_feat.shape[-1])
                            fig_fm, axes_fm = plt.subplots(2, 8, figsize=(11, 3.0))
                            for i, ax in enumerate(axes_fm.ravel()):
                                ax.axis("off")
                                if i < n_filters:
                                    fmap = chosen_feat[:, :, i]
                                    ax.imshow(fmap, cmap="viridis")
                                    ax.set_title(f"F{i + 1}", fontsize=8)
                            plt.tight_layout()
                            st.pyplot(fig_fm, width="stretch")
                            plt.close(fig_fm)

    # -------------------------------------------------------------------------
    # TAB 4: Draw & Predict
    # -------------------------------------------------------------------------
    with tab_draw:
        st.subheader("Live Interactive Handwritten Digit Canvas")
        if st.session_state["model"] is None:
            st.info("Train a model in **Train DL Model** (or load a saved model) before predicting.")
        elif not CANVAS_AVAILABLE:
            st.warning(
                "`streamlit-drawable-canvas` is not installed. Run "
                "`pip install \"streamlit-drawable-canvas[image]>=0.10.0\"` to enable "
                "the drawing pad, or use the **Upload Image & Batch CSV** tab."
            )
        else:
            d1, d2 = st.columns([1.05, 1.45])
            with d1:
                stroke_w = st.slider("Brush Stroke Width", 8, 36, 22)
                use_center_draw = st.checkbox(
                    "MNIST Center-of-Mass Preprocessing",
                    value=True,
                    help="Crops and centers your drawn digit just like MNIST for higher accuracy.",
                )
                canvas_kwargs: Dict[str, Any] = {
                    "fill_color": "rgba(255, 255, 255, 1)",
                    "stroke_width": stroke_w,
                    "stroke_color": "#FFFFFF",
                    "background_color": "#000000",
                    "height": 280,
                    "width": 280,
                    "drawing_mode": "freedraw",
                    "update_streamlit": True,
                    "key": "digit_canvas",
                }
                if "return_image_data" in CANVAS_PARAMS:
                    canvas_kwargs["return_image_data"] = True
                canvas_res = st_canvas(**canvas_kwargs)
                st.caption("Tip: Draw one large digit (0–9) clearly in white on the black pad.")

            with d2:
                img_data = None
                if canvas_res is not None:
                    try:
                        img_data = canvas_res.image_data
                    except RuntimeError:
                        img_data = None

                raw_draw, mnist_draw = preprocess_canvas_rgba(img_data, use_centering=use_center_draw)
                if mnist_draw is None:
                    st.info("Draw a digit on the canvas to see the preprocessed 28×28 input and live prediction.")
                else:
                    pv1, pv2 = st.columns(2)
                    with pv1:
                        st.caption("Raw Canvas Input")
                        st.image(np.clip(raw_draw, 0.0, 1.0), width=150)
                    with pv2:
                        st.caption("Preprocessed 28×28 Tensor")
                        st.image(np.clip(mnist_draw, 0.0, 1.0), width=150)

                    probs_draw = predict_probabilities(
                        st.session_state["model"],
                        st.session_state["model_backend"],
                        mnist_draw,
                    )[0]
                    show_prediction_result(probs_draw, label_hint="Predicted Drawn Digit")

    # -------------------------------------------------------------------------
    # TAB 5: Upload Image & Batch CSV Prediction
    # -------------------------------------------------------------------------
    with tab_upload:
        if st.session_state["model"] is None:
            st.info("Train a model in **Train DL Model** (or load a saved model) before predicting.")
        else:
            st.subheader("1. Single Image Upload (Photo / Scan / PNG)")
            u_file = st.file_uploader(
                "Upload a handwritten digit image",
                type=["png", "jpg", "jpeg", "webp", "bmp"],
                key="single_img_uploader",
            )
            uc1, uc2, uc3, uc4 = st.columns(4)
            with uc1:
                inv_mode = st.selectbox(
                    "Background Polarity",
                    options=["auto", "force_invert", "no_invert"],
                    format_func=lambda k: {
                        "auto": "Auto-detect (Recommended)",
                        "force_invert": "Light paper → Invert",
                        "no_invert": "Already white-on-black",
                    }[k],
                )
            with uc2:
                do_thresh = st.checkbox("Auto Threshold (Otsu)", value=True)
            with uc3:
                manual_t = None
                if do_thresh:
                    use_manual = st.checkbox("Override threshold", value=False)
                    if use_manual:
                        manual_t = st.slider("Threshold (0–255)", 10, 245, 128)
            with uc4:
                use_center_up = st.checkbox("Center Digit (MNIST)", value=True)
                thicken = st.slider("Thicken Strokes", 0, 3, 0)

            if u_file is not None:
                try:
                    pil_in = Image.open(u_file)
                    raw_u, clean_u, mnist_u, pinfo = preprocess_uploaded_image(
                        pil_in,
                        invert_mode=inv_mode,
                        apply_threshold=do_thresh,
                        manual_threshold=manual_t,
                        use_centering=use_center_up,
                        thicken_steps=thicken,
                    )
                    i1, i2, i3 = st.columns(3)
                    with i1:
                        st.caption(f"Original ({pinfo['orig_size']})")
                        st.image(np.clip(raw_u, 0.0, 1.0), width=165)
                    with i2:
                        st.caption(
                            f"Cleaned (Inverted: {pinfo['inverted']}, Thresh: {pinfo['threshold']})"
                        )
                        st.image(np.clip(clean_u, 0.0, 1.0), width=165)
                    with i3:
                        st.caption("Model Input (28×28)")
                        st.image(np.clip(mnist_u, 0.0, 1.0), width=165)

                    probs_up = predict_probabilities(
                        st.session_state["model"],
                        st.session_state["model_backend"],
                        mnist_u,
                    )[0]
                    show_prediction_result(probs_up, label_hint="Predicted Uploaded Digit")
                except Exception as exc:
                    st.error(f"Could not process image: {exc}")

            # Quick random test-set verifier
            test_X = st.session_state["test_X"]
            test_y = st.session_state["test_y"]
            if test_X is not None and test_y is not None:
                st.divider()
                st.subheader("2. Quick Held-Out Test Image Check")
                if st.button("Pick Random Held-Out Test Digit"):
                    st.session_state["sample_test_idx"] = int(np.random.randint(0, len(test_y)))
                sidx = int(st.session_state["sample_test_idx"]) % len(test_y)
                s_img = test_X[sidx].squeeze()
                s_true = int(test_y[sidx])
                s_probs = predict_probabilities(
                    st.session_state["model"], st.session_state["model_backend"], s_img
                )[0]
                sc1, sc2 = st.columns([0.8, 2.2])
                with sc1:
                    st.image(np.clip(s_img, 0.0, 1.0), caption=f"Test #{sidx} • True Label: {s_true}", width=160)
                with sc2:
                    show_prediction_result(
                        s_probs,
                        label_hint=f"Predicted (True Label: {s_true})",
                    )

            # Batch CSV Prediction
            st.divider()
            st.subheader("3. Batch CSV Prediction (Kaggle `test.csv` or Custom CSV)")
            b_file = st.file_uploader(
                "Upload unlabeled or labeled digit CSV / XLSX / JSON for batch inference",
                type=["csv", "xlsx", "xls", "json", "ipynb"],
                key="batch_csv_uploader",
            )
            if b_file is not None:
                raw_b = b_file.getvalue()
                issue_b = inspect_raw_file(raw_b, b_file.name)
                if issue_b is not None:
                    st.error(f"{issue_b['title']} — {issue_b['message']}")
                else:
                    try:
                        with st.spinner("Running batch predictions..."):
                            b_bundle = load_tabular_bytes(
                                raw_b, b_file.name, allow_unlabeled=True
                            )
                            b_probs = predict_probabilities(
                                st.session_state["model"],
                                st.session_state["model_backend"],
                                b_bundle["X"],
                            )
                            b_preds = np.argmax(b_probs, axis=1)
                            b_conf = b_probs.max(axis=1)

                        out_df = pd.DataFrame({
                            "ImageId": np.arange(1, len(b_preds) + 1),
                            "Label": b_preds,
                            "Confidence": np.round(b_conf, 4),
                        })
                        if b_bundle["y"] is not None:
                            out_df["TrueLabel"] = b_bundle["y"]
                            out_df["Correct"] = b_preds == b_bundle["y"]
                            st.success(
                                f"Batch Accuracy on `{b_file.name}`: "
                                f"**{(b_preds == b_bundle['y']).mean() * 100:.2f}%** "
                                f"({len(b_preds):,} images)"
                            )
                        else:
                            st.success(f"Predicted **{len(b_preds):,}** images from `{b_file.name}`!")

                        show_n = min(16, len(b_preds))
                        fig_b = render_digit_grid(
                            b_bundle["X"][:show_n],
                            labels=b_bundle["y"][:show_n] if b_bundle["y"] is not None else None,
                            preds=b_preds[:show_n],
                            confs=b_conf[:show_n],
                            ncols=8,
                        )
                        st.pyplot(fig_b, width="stretch")
                        plt.close(fig_b)

                        st.dataframe(out_df.head(50), width="stretch", height=220)
                        st.download_button(
                            label="Download `predictions.csv`",
                            data=out_df.to_csv(index=False).encode("utf-8"),
                            file_name="predictions.csv",
                            mime="text/csv",
                        )
                    except Exception as exc:
                        st.error(f"Batch prediction error: {exc}")

    # -------------------------------------------------------------------------
    # TAB 6: Project Guide & Submission Checklist
    # -------------------------------------------------------------------------
    with tab_guide:
        st.subheader("AI Project Submission Checklist (Topic No. 6)")
        has_valid_csv = any(
            p.name.lower() in {"dataset.csv", "mnist_train.csv", "train.csv", "mnist.csv", "digits.csv"}
            for p in local_all_files
        )
        has_req = (APP_DIR / "requirements.txt").exists()
        has_app = (APP_DIR / "app.py").exists()
        has_report = any(p.suffix.lower() == ".pdf" for p in local_all_files)
        has_model = MODEL_KERAS_PATH.exists() or MODEL_SKLEARN_PATH.exists()

        checklist_df = pd.DataFrame([
            {"Mandatory File": "1. Code File (`app.py`)", "Status": "Ready" if has_app else "Missing", "Details": f"Located at `{APP_DIR / 'app.py'}`"},
            {"Mandatory File": "2. Dataset File (`.csv` / `.xlsx` / `.json`)", "Status": "Ready" if has_valid_csv else "Action Needed", "Details": "Use Tab 1 → Save `Dataset.csv` (10k rows recommended for GitHub <25 MB limit)."},
            {"Mandatory File": "3. Requirements File (`requirements.txt`)", "Status": "Ready" if has_req else "Missing", "Details": "Includes Streamlit, TensorFlow/Keras, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Plotly, Pillow, OpenPyXL, Drawable Canvas."},
            {"Mandatory File": "4. Project Report (`report.pdf`)", "Status": "Ready" if has_report else "To Do", "Details": "Export brief overview + screenshots of Tabs 1–4 working UI and outputs."},
            {"Mandatory File": "Optional: Saved Model (`.keras`)", "Status": "Ready" if has_model else "Not trained yet", "Details": "Auto-saved after training in Tab 2."},
        ])
        st.dataframe(checklist_df, width="stretch", hide_index=True)

        st.markdown("### Why `Dataset.csv.ipynb` Failed Validation")
        st.markdown(
            "- A file ending in `.ipynb` is a **Jupyter Notebook JSON** containing Markdown text "
            "and links — **not** pixel rows for training a neural network.\n"
            "- On Kaggle, go to the **Digit Recognizer** competition → **Data** tab → download `train.csv` "
            "(42,000 × 785), **or** simply load **Official MNIST (Keras)** in this app's sidebar and click "
            "**Save `Dataset.csv` into Project Folder**."
        )

        st.markdown("### Recommended Setup & Run Commands")
        st.code(
            "# Python 3.10 - 3.13 is recommended for official TensorFlow wheels\n"
            "python -m venv .venv\n"
            ".venv\\Scripts\\activate\n"
            "pip install -r requirements.txt\n"
            "streamlit run app.py",
            language="powershell",
        )

        st.markdown("### Suggested Screenshots for `report.pdf`")
        st.markdown(
            "1. **Dataset Explorer**: Class distribution bar chart + mean digit prototype grid (0–9)\n"
            "2. **Model Training**: CNN architecture layers summary + training accuracy completion banner\n"
            "3. **Evaluation**: Accuracy/Loss curves + Confusion Matrix heatmap + Misclassified error analysis\n"
            "4. **Conv2D Feature Maps**: Visualizing learned convolutional filters\n"
            "5. **Live Demo**: Drawing a digit on the canvas + predicted probability bar chart"
        )

        st.markdown("### Public GitHub Submission Steps")
        st.code(
            "git init\n"
            "git add app.py requirements.txt Dataset.csv report.pdf\n"
            'git commit -m "Add Handwritten Digit Recognition System (Topic 6)"\n'
            "git branch -M main\n"
            "git remote add origin https://github.com/<your-username>/<repo-name>.git\n"
            "git push -u origin main",
            language="bash",
        )


if __name__ == "__main__":
    main()
