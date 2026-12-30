"""Utility helpers for the Diabetic Retinopathy screening prototype.

This file contains:
- Tunable settings and thresholds (edit these to tune the app).
- Image decoding and preprocessing that match the training pipeline.
- Image quality check with OpenCV (size, blur, brightness).
- Referral advice for each stage, Google Maps search link builder.
- Loader for the sample hospitals CSV.
"""

from io import BytesIO
import urllib.parse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tensorflow.keras.applications.efficientnet import preprocess_input

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
IMG_SIZE = 384  # model input size (384 x 384 RGB)
USE_CLAHE = True  # apply CLAHE contrast enhancement, same as in training

# Class order of the softmax output. Index 0..4 matches the model output.
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

# Show a low-confidence warning when the top probability is below this value.
CONFIDENCE_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Image quality thresholds (tune these if needed)
# ---------------------------------------------------------------------------
MIN_IMAGE_SIDE = 224        # minimum length of the shorter image side, in pixels
BLUR_THRESHOLD = 60.0       # variance of Laplacian; lower value = blurrier image
DARK_THRESHOLD = 35.0       # mean brightness; lower value = too dark
BRIGHT_THRESHOLD = 225.0    # mean brightness; higher value = too bright

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "dr_model_improved.keras"
HOSPITALS_PATH = BASE_DIR / "data" / "hospitals.csv"

# ---------------------------------------------------------------------------
# Referral advice for each predicted stage
# ---------------------------------------------------------------------------
# "specialist_type" is also used to filter the sample hospitals CSV and to
# build the Google Maps search link. None means no specialist is needed.
STAGE_ADVICE = {
    "No DR": {
        "specialist_type": None,
        "specialist": "No specialist needed now",
        "timing": "Routine yearly eye check-up",
        "advice": "No signs of diabetic retinopathy were predicted. Continue your routine yearly eye check-up.",
        "urgency": "Routine",
        "badge": "GREEN - Routine",
        "colour": "green",
        "hex": "#2e7d32",
        "text": "#ffffff",
    },
    "Mild": {
        "specialist_type": "Ophthalmologist",
        "specialist": "Ophthalmologist",
        "timing": "Follow-up within about 1 year",
        "advice": "Mild changes were predicted. See an ophthalmologist for a proper eye examination within about 1 year.",
        "urgency": "Low",
        "badge": "YELLOW - Follow-up within about 1 year",
        "colour": "yellow",
        "hex": "#f9a825",
        "text": "#212121",
    },
    "Moderate": {
        "specialist_type": "Ophthalmologist",
        "specialist": "Ophthalmologist",
        "timing": "Within about 3-6 months",
        "advice": "Moderate changes were predicted. See an ophthalmologist within about 3-6 months.",
        "urgency": "Medium",
        "badge": "ORANGE - Within about 3-6 months",
        "colour": "orange",
        "hex": "#ef6c00",
        "text": "#ffffff",
    },
    "Severe": {
        "specialist_type": "Retina specialist",
        "specialist": "Retina specialist",
        "timing": "Urgent referral",
        "advice": "Severe changes were predicted. Get an urgent referral to a retina specialist.",
        "urgency": "High",
        "badge": "RED - Urgent referral",
        "colour": "red",
        "hex": "#c62828",
        "text": "#ffffff",
    },
    "Proliferative DR": {
        "specialist_type": "Retina specialist",
        "specialist": "Retina specialist",
        "timing": "Urgent referral",
        "advice": "Proliferative changes were predicted. Get an urgent referral to a retina specialist.",
        "urgency": "Urgent",
        "badge": "RED - Urgent referral",
        "colour": "red",
        "hex": "#c62828",
        "text": "#ffffff",
    },
}

# Fallback advice, used only if an unknown stage name is given.
UNKNOWN_ADVICE = {
    "specialist_type": None,
    "specialist": "Consult a qualified doctor",
    "timing": "As advised by your doctor",
    "advice": "The stage is not recognised. Please consult a qualified doctor.",
    "urgency": "Unknown",
    "badge": "GREY - Unknown",
    "colour": "grey",
    "hex": "#616161",
    "text": "#ffffff",
}

# Columns expected in data/hospitals.csv.
HOSPITAL_COLUMNS = ["name", "city", "type", "website"]


# ---------------------------------------------------------------------------
# Image decoding and preprocessing
# ---------------------------------------------------------------------------
def decode_image(image_bytes):
    """Decode raw file bytes into an RGB NumPy image (uint8).

    Raises ValueError with a friendly message if the file is not a valid image.
    """
    try:
        with Image.open(BytesIO(image_bytes)) as pil_img:
            # Fix phone photo rotation, if any, then convert to RGB (drop alpha).
            pil_img = ImageOps.exif_transpose(pil_img)
            img_rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError(
            "The file could not be read as an image. "
            "Please upload a valid JPG or PNG fundus photograph."
        ) from exc

    if img_rgb.size == 0 or img_rgb.ndim != 3:
        raise ValueError("The image is empty or damaged. Please upload another image.")
    return img_rgb


def letterbox_resize(img_rgb, size=IMG_SIZE):
    """Resize the image to fit a size x size square, keeping the aspect ratio.

    Empty space is filled with black padding. Same step as in training.
    """
    height, width = img_rgb.shape[:2]
    scale = size / max(height, width)  # fit the longer side into the square
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))

    # INTER_AREA is better for shrinking, INTER_LINEAR for enlarging.
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=interpolation)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y_offset = (size - new_h) // 2
    x_offset = (size - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas


def apply_clahe(img_rgb):
    """CLAHE on the L channel in LAB space (contrast enhancement, same as in training)."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)


def preprocess_image(img_rgb):
    """Prepare an RGB image for the model.

    Steps: CLAHE, then letterbox resize to 384x384, then EfficientNet preprocess_input
    (EfficientNet keeps pixel values 0..255; normalization is inside the model).
    Returns a batch of shape (1, 384, 384, 3).
    """
    img = apply_clahe(img_rgb) if USE_CLAHE else img_rgb
    square = letterbox_resize(img, IMG_SIZE)
    batch = np.expand_dims(square.astype(np.float32), axis=0)
    return preprocess_input(batch)


# ---------------------------------------------------------------------------
# Image quality check (OpenCV)
# ---------------------------------------------------------------------------
def check_image_quality(img_rgb):
    """Check size, blur and brightness of an RGB image.

    Returns a dictionary with:
    - passed: True if all checks pass
    - issues: list of friendly problem messages
    - blur_score: variance of the Laplacian on the grayscale image (higher = sharper)
    - brightness: mean grayscale intensity (0..255)
    - width, height: image size in pixels
    """
    height, width = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Blur check: low variance of Laplacian means few sharp edges.
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Brightness check: mean grayscale intensity.
    brightness = float(gray.mean())

    issues = []
    if min(width, height) < MIN_IMAGE_SIDE:
        issues.append(
            f"Image is too small ({width} x {height} pixels). "
            f"Use an image with at least {MIN_IMAGE_SIDE} pixels on the shorter side."
        )
    if blur_score < BLUR_THRESHOLD:
        issues.append(
            f"Image looks blurry (sharpness score {blur_score:.1f}, "
            f"expected at least {BLUR_THRESHOLD:.0f})."
        )
    if brightness < DARK_THRESHOLD:
        issues.append(
            f"Image is too dark (average brightness {brightness:.1f}, "
            f"expected at least {DARK_THRESHOLD:.0f})."
        )
    if brightness > BRIGHT_THRESHOLD:
        issues.append(
            f"Image is too bright (average brightness {brightness:.1f}, "
            f"expected at most {BRIGHT_THRESHOLD:.0f})."
        )

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "blur_score": blur_score,
        "brightness": brightness,
        "width": width,
        "height": height,
    }


# ---------------------------------------------------------------------------
# Referral advice and Google Maps link
# ---------------------------------------------------------------------------
def get_advice(stage_name):
    """Return the referral advice dictionary for a stage name."""
    return STAGE_ADVICE.get(stage_name, UNKNOWN_ADVICE)


def build_maps_url(specialist_type):
    """Build a Google Maps search link for '<specialist type> near me'."""
    query = f"{specialist_type} near me"
    return "https://www.google.com/maps/search/" + urllib.parse.quote(query)


# ---------------------------------------------------------------------------
# Sample hospitals table
# ---------------------------------------------------------------------------
def load_hospitals(specialist_type, csv_path=HOSPITALS_PATH):
    """Load the sample hospitals CSV and filter rows by specialist type.

    Returns a tuple (dataframe, message):
    - If the data is usable: (filtered DataFrame, None)
    - If there is nothing to show or a problem: (None, friendly message)
    """
    path = Path(csv_path)

    if not path.exists():
        return None, "Sample hospital list not found (data/hospitals.csv). Add the CSV file to see it here."
    if path.stat().st_size == 0:
        return None, "Sample hospital list is empty (data/hospitals.csv)."

    try:
        df = pd.read_csv(path)
    except Exception:
        return None, "Sample hospital list could not be read. Please check data/hospitals.csv."

    df = df.fillna("")
    missing = [col for col in HOSPITAL_COLUMNS if col not in df.columns]
    if missing:
        return None, "Sample hospital list is missing columns: " + ", ".join(missing) + "."
    if df.empty:
        return None, "Sample hospital list is empty (data/hospitals.csv)."

    if not specialist_type:
        return None, "No specialist referral is needed for this stage."

    # Filter by specialist type (case-insensitive, ignores extra spaces).
    type_column = df["type"].astype(str).str.strip().str.lower()
    mask = type_column == specialist_type.strip().lower()
    filtered = df[mask][HOSPITAL_COLUMNS].reset_index(drop=True)

    if filtered.empty:
        return None, f"No sample hospitals found for '{specialist_type}' in data/hospitals.csv."
    return filtered, None
