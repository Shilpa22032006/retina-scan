"""Improved training pipeline for the diabetic-retinopathy classifier.

How to use in Google Colab
--------------------------
1. Upload notebooks/dr_improved_training.ipynb to Google Colab
   (File > Upload notebook), or open it from Drive.
2. Runtime > Change runtime type > T4 GPU.
3. Put the APTOS 2019 data (train.csv + train_images) in
   /content/drive/MyDrive/DR_Project/aptos (auto-detected; edit CONFIG if needed).
4. Put the current model (dr_project/models/dr_model.keras) at
   /content/drive/MyDrive/DR_Project/models/dr_model.keras to reproduce the baseline.
5. Runtime > Run all. Results, checkpoints and reports go to
   /content/drive/MyDrive/DR_Project/improved_runs.

How to use on Kaggle Notebooks
------------------------------
1. Create a Kaggle notebook (File > Import Notebook) and upload this .ipynb.
2. Notebook settings: Accelerator = GPU T4 x2 (or P100), Internet = On.
3. Add Input: the competition data "aptos2019-blindness-detection" (join the
   competition first to accept its rules) or your own private upload of the
   same train.csv + train_images. Everything under /kaggle/input is searched
   automatically for train.csv + train_images/.
4. Optional: add dr_model.keras as a private dataset (New Dataset) so step 1
   can rebuild the baseline report. It is searched under /kaggle/input too.
5. Run all. Results go to /kaggle/working/improved_runs and one zip file
   /kaggle/working/improved_runs.zip (download it from the Output panel).
   The image cache is kept in /kaggle/temp (not saved) and is rebuilt on rerun.

This .py file is the source of the notebook: cells are separated by "# %%" lines
("# %% [markdown]" = markdown cell, "# %% [smoke-skip]" = skipped by the local
smoke test). build_notebook.py in this folder turns it into the .ipynb.

Split protocol (no leakage)
---------------------------
* The old validation split (train_test_split(test_size=0.2, random_state=42,
  stratify) of the 3662 labelled APTOS images -> 2929 train / 733 val) is kept as
  the locked TEST set (733 images). Improved models never train on it and never
  use it for early stopping or model selection. It is used once in the final
  stage (and to regenerate the baseline numbers from step 1).
* The 2929 old-training images are split again (stratified, 15% -> 439 images)
  into "new train" (2490) and "new val" (439). All early stopping, checkpointing
  and ensemble selection use ONLY the new val set.
* No image id appears in two sets (asserted in code).
"""
# %% [markdown]
# # Improved training for the diabetic-retinopathy classifier (Colab T4)
#
# **Goal:** more correct predictions, higher macro F1, higher recall on Severe and
# Proliferative DR. Report quadratic weighted kappa (QWK) together with accuracy.
#
# **How to use (Google Colab):** upload this notebook to Google Colab, set the
# runtime to **T4 GPU**, then **Run all**. Results are saved to Google Drive under
# `MyDrive/DR_Project/improved_runs`.
#
# **How to use (Kaggle Notebooks):** import this notebook on Kaggle, set the
# Accelerator to **GPU T4 x2** and Internet to **On**, add the competition data
# `aptos2019-blindness-detection` with **+ Add Input** (and, optional, your
# `dr_model.keras` as a private dataset), then **Run all**. Results go to
# `/kaggle/working/improved_runs` and to `/kaggle/working/improved_runs.zip` for
# download. The paths are detected automatically on both platforms.
#
# **What the cells do (in order):**
# 1. Check the runtime (GPU, library versions).
# 2. Mount Google Drive, find the dataset and the saved baseline model.
# 3. Build the locked test set / new train / new val split and save the split CSVs.
# 4. Build a small image cache (CLAHE + letterbox resize to 384 or 224, saved as JPEG).
# 5. Step 1: load the saved model, rebuild its confusion matrix and classification
#    report on its 733-image validation set (= our locked test set).
# 6. Train experiments E0-E4 with class weights, stronger augmentation and two-stage
#    training (frozen head, then fine-tune), early stopping on **validation macro F1**.
#    Checkpoints go to Drive after every improvement.
# 7. Final stage: test-time augmentation (TTA), greedy ensemble chosen on the new
#    validation set only, and **one** evaluation on the locked test set.
# 8. Write `REPORT.md`, curves, confusion matrices and CSV tables to Drive.
#
# **Rules kept in code:** no training on validation data; test set never used for
# choices; every number in the report is computed by this notebook.
#
# **Expected time:** about 2-3 hours on a Colab T4 (E3 EfficientNetB3 is the slowest).
# Finished experiments are skipped when you re-run, so a disconnect does not lose
# finished work.

# %% [smoke-skip]
# 1. Runtime + libraries. Colab already has TensorFlow; we only add a few helpers.
import subprocess
import sys

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless", "scikit-learn", "matplotlib", "pandas"],
    check=False,
)
print("Libraries ready.")

# %%
# Imports and runtime check
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = ("KAGGLE_KERNEL_RUN_TYPE" in os.environ) or Path("/kaggle/input").is_dir()
print("tensorflow", tf.__version__, "| keras", keras.__version__, "| opencv", cv2.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
print("GPU devices:", [d.name for d in tf.config.list_physical_devices("GPU")] or "NONE (training on CPU will be extremely slow)")
print("In Colab:", IN_COLAB, "| In Kaggle:", IN_KAGGLE)

# %% [smoke-skip]
# 2. Mount Google Drive (results and checkpoints are written there)
if IN_COLAB:
    from google.colab import drive

    drive.mount("/content/drive")
elif IN_KAGGLE:
    print("Kaggle: no Google Drive mount. Outputs go to /kaggle/working/improved_runs.")
else:
    print("Not in Colab: skipping Google Drive mount.")

# %%
# 3. Settings. Edit these values if your Drive folders have other names.
CONFIG = {
    # Project folder on Google Drive (the notebook used DR_Project for the dataset).
    "DRIVE_PROJECT_DIR": "/content/drive/MyDrive/DR_Project",
    # Where all outputs go. None -> <DRIVE_PROJECT_DIR>/improved_runs (or ./improved_runs outside Colab).
    "OUTPUT_DIR": None,
    # Folders searched (in order) for train.csv + train_images/. "{DRIVE}" = DRIVE_PROJECT_DIR.
    # On Kaggle, /kaggle/input is also searched (any depth up to 3).
    "DATASET_DIR_CANDIDATES": [
        "{DRIVE}/aptos", "{DRIVE}/aptos/extracted", "{DRIVE}", "/content/aptos", "/content/aptos/extracted",
        "/kaggle/input/aptos2019-blindness-detection", "/kaggle/input/aptos",
    ],
    # Saved baseline model (step 1). "{DRIVE}" = DRIVE_PROJECT_DIR.
    # On Kaggle, /kaggle/input and /kaggle/working are also searched for dr_model.keras.
    "BASELINE_MODEL_CANDIDATES": ["{DRIVE}/models/dr_model.keras", "/content/dr_model.keras", "/kaggle/input/dr-baseline-model/dr_model.keras"],
    "BASELINE_IMG_SIZE": 224,
    # Local fast cache folder. None -> /content/drcache on Colab, /kaggle/temp/drcache on Kaggle, else <OUTPUT_DIR>/cache.
    "CACHE_PARENT": None,
    "BACKUP_CACHE_TO_DRIVE": True,  # always False on Kaggle (no Drive there)
    # Split settings (see the protocol in the header).
    "SPLIT_SEED": 42,
    "VAL_FRACTION_OF_ORIG_TRAIN": 0.15,
    # Two-stage training budget.
    "EPOCHS_HEAD": 8,        # stage 1: base frozen, head only
    "EPOCHS_FINETUNE": 40,   # stage 2: last base layers unfrozen (30-50 total per experiment)
    "PATIENCE_HEAD": 3,      # early stopping on validation macro F1
    "PATIENCE_FINETUNE": 8,  # early stopping on validation macro F1
    "MIN_DELTA": 1e-4,       # minimum macro F1 gain to count as an improvement
    "MIXED_PRECISION": True, # float16 on T4 (keep True on GPU, False on CPU)
    "WEIGHTS": "imagenet",   # backbone starting weights
    "NUM_WORKERS": 4,        # threads for the image cache
    # Evaluation.
    "TTA_MODES": ["none", "h", "v", "hv"],  # test-time augmentation: original + flips
    "ENSEMBLE_MAX_MEMBERS": 8,
    "ENSEMBLE_MIN_GAIN": 0.002,  # ensemble replaces the best single model only if val macro F1 is better by this much
    # What to run.
    "RUN_BASELINE_EVAL": True,
    "RUN_EXPERIMENTS": True,
    "RUN_FINAL_STAGE": True,
    "AUTO_E4": True,         # after E0-E3, add E4 = best 384+CLAHE backbone with stronger rare-class weights
    "FORCE_RERUN": False,    # True -> redo finished experiments from scratch
    "EXPERIMENT_NAMES": None,  # e.g. ["E1_mnv2_384_clahe"] to train only some experiments; None = all
}

# Local hook for the smoke test (never set on Colab).
_smoke_cfg = os.environ.get("DR_SMOKE_CONFIG")
if _smoke_cfg:
    exec(compile(open(_smoke_cfg, encoding="utf-8").read(), _smoke_cfg, "exec"))

# %%
# 4. Paths, dataset lookup, splits
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
NUM_CLASSES = 5
LABELS = [0, 1, 2, 3, 4]


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def resolve_config(cfg):
    """Fill in paths, using the project folder on Drive when it exists."""
    cfg = dict(cfg)
    drive_project = Path(cfg["DRIVE_PROJECT_DIR"])
    if not drive_project.exists():
        for cand in (Path("/content/drive/MyDrive/DR_Project"), Path("/content/drive/MyDrive/dr_project"), Path("/content/drive/MyDrive/DR_Project_improved")):
            if cand.exists() and cand != drive_project:
                drive_project = cand
                print("Note: DRIVE_PROJECT_DIR not found; using", cand)
                break
    cfg["DRIVE_PROJECT_DIR"] = str(drive_project)
    fill = {"DRIVE": str(drive_project)}
    for key in ("DATASET_DIR_CANDIDATES", "BASELINE_MODEL_CANDIDATES"):
        cfg[key] = [c.format(**fill) for c in cfg[key]]
    if not cfg.get("OUTPUT_DIR"):
        if IN_COLAB and drive_project.is_dir():
            cfg["OUTPUT_DIR"] = str(drive_project / "improved_runs")
        else:
            cfg["OUTPUT_DIR"] = str(Path("improved_runs").resolve())
    if not cfg.get("CACHE_PARENT"):
        cfg["CACHE_PARENT"] = "/content/drcache" if IN_COLAB else str(Path(cfg["OUTPUT_DIR"]) / "cache")
    if IN_KAGGLE:
        # No Google Drive on Kaggle. Results go to /kaggle/working (saved as notebook output).
        cfg["OUTPUT_DIR"] = "/kaggle/working/improved_runs"
        cfg["CACHE_PARENT"] = "/kaggle/temp/drcache"  # temporary disk, not part of the saved output
        cfg["BACKUP_CACHE_TO_DRIVE"] = False  # keep the output zip small
    return cfg


CONFIG = resolve_config(CONFIG)
RUN_DIR = Path(CONFIG["OUTPUT_DIR"])
RUN_DIR.mkdir(parents=True, exist_ok=True)
EXPERIMENTS_DIR = RUN_DIR / "experiments"
CACHE_PARENT = Path(CONFIG["CACHE_PARENT"])
CACHE_PARENT.mkdir(parents=True, exist_ok=True)

if CONFIG["MIXED_PRECISION"] and tf.config.list_physical_devices("GPU"):
    keras.mixed_precision.set_global_policy("mixed_float16")
print("Mixed precision policy:", keras.mixed_precision.global_policy())
print("Output folder:", RUN_DIR)


def _has_pngs(p, minimum=1000):
    try:
        return sum(1 for _ in p.glob("*.png")) >= minimum
    except OSError:
        return False


def looks_like_dataset(p):
    p = Path(p)
    if not (p / "train.csv").is_file():
        return False
    return (p / "train_images").is_dir() or _has_pngs(p)


def images_dir_for(p):
    """Folder that holds <id_code>.png (train_images/ if present, else the dataset folder itself)."""
    p = Path(p)
    return p / "train_images" if (p / "train_images").is_dir() else p


def find_dataset_dir(candidates, search_root):
    """Return the first folder that contains train.csv and train_images/."""
    for c in candidates:
        if looks_like_dataset(c):
            return Path(c)
    root = Path(search_root)
    if root.is_dir():
        for dirpath, dirnames, _ in os.walk(root):
            here = Path(dirpath)
            if looks_like_dataset(here):
                return here
            if len(here.relative_to(root).parts) >= 3:
                dirnames[:] = []  # do not walk too deep
    return None


def make_splits(all_df, seed, val_fraction):
    """Make the locked test set and the new train/val split.

    test  = old validation split (test_size=0.2, random_state=42, stratify) -> 733 images.
    val   = val_fraction of the old 2929 training images (stratified by seed).
    train = the rest of the old training images.
    """
    old_train, old_val = train_test_split(all_df, test_size=0.2, random_state=42, stratify=all_df["diagnosis"])
    new_train, new_val = train_test_split(old_train, test_size=val_fraction, random_state=seed, stratify=old_train["diagnosis"])
    splits = {
        "train": new_train.reset_index(drop=True),
        "val": new_val.reset_index(drop=True),
        "test": old_val.reset_index(drop=True),
    }
    # Hard checks: no image in two sets, and the test set is the baseline's validation set.
    ids = {k: set(v["id_code"].astype(str)) for k, v in splits.items()}
    assert not (ids["train"] & ids["val"]), "train/val overlap!"
    assert not (ids["train"] & ids["test"]), "train/test overlap!"
    assert not (ids["val"] & ids["test"]), "val/test overlap!"
    assert ids["train"] | ids["val"] | ids["test"] == set(all_df["id_code"].astype(str)), "split does not cover all images"
    counts = {int(k): int(v) for k, v in splits["test"]["diagnosis"].value_counts().sort_index().items()}
    print("Test set class counts:", counts, "| matches baseline val split (361/74/200/39/59):", counts == {0: 361, 1: 74, 2: 200, 3: 39, 4: 59})
    return splits


dataset_dir = find_dataset_dir(CONFIG["DATASET_DIR_CANDIDATES"], CONFIG["DRIVE_PROJECT_DIR"])
if dataset_dir is None and Path("/kaggle/input").is_dir():
    dataset_dir = find_dataset_dir([], "/kaggle/input")  # Kaggle: added datasets and competitions live here
if dataset_dir is None:
    raise FileNotFoundError(
        "APTOS dataset not found. Looked in:\n  " + "\n  ".join(CONFIG["DATASET_DIR_CANDIDATES"]) +
        "\n(On Kaggle: /kaggle/input was searched too; add the data with + Add Input.)" +
        "\nSet CONFIG['DATASET_DIR_CANDIDATES'] to the folder that contains train.csv and train_images/."
    )
DATASET_DIR = dataset_dir
IMAGES_DIR = images_dir_for(DATASET_DIR)
all_df = pd.read_csv(DATASET_DIR / "train.csv")
print("Dataset folder:", DATASET_DIR, "| labelled images:", len(all_df))

missing_imgs = [c for c in all_df["id_code"].astype(str) if not (IMAGES_DIR / (c + ".png")).is_file()]
if missing_imgs:
    raise FileNotFoundError(f"{len(missing_imgs)} images from train.csv are missing in {IMAGES_DIR}, e.g. {missing_imgs[:3]}")

splits = make_splits(all_df, CONFIG["SPLIT_SEED"], CONFIG["VAL_FRACTION_OF_ORIG_TRAIN"])
SPLITS_DIR = RUN_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)
for name, df in splits.items():
    df.to_csv(SPLITS_DIR / (name + ".csv"), index=False)
    missing_imgs = [c for c in df["id_code"].astype(str) if not (IMAGES_DIR / (c + ".png")).is_file()]
    if missing_imgs:
        raise FileNotFoundError(f"{name}: {len(missing_imgs)} image files missing, e.g. {missing_imgs[:3]}")
print(pd.DataFrame({k: v["diagnosis"].value_counts().sort_index() for k, v in splits.items()}))
print("Splits saved to", SPLITS_DIR, "(train=%d, val=%d, test=%d)" % (len(splits["train"]), len(splits["val"]), len(splits["test"])))

# Split CSVs are the fixed, auditable split: later runs reuse them if the seed changes.
CTX = {"splits": splits, "all_df": all_df, "images_dir": IMAGES_DIR}

# %%
# 5. Preprocessing (CLAHE + letterbox resize) and the on-disk image cache
def apply_clahe(img_rgb):
    """CLAHE on the L channel in LAB space (contrast enhancement, same for train/val/test/app)."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)


def letterbox_resize(img_rgb, size):
    """Resize to fit a size x size square with the aspect ratio kept; pad with black."""
    h, w = img_rgb.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=interp)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y0, x0 = (size - new_h) // 2, (size - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def tag_for(img_size, clahe):
    return "%d_%s" % (int(img_size), "clahe" if clahe else "plain")


def cache_dir_for(tag):
    return CACHE_PARENT / tag


def drive_cache_zip(tag):
    return RUN_DIR / "cache" / (tag + ".zip")


def _cache_one(task):
    """Worker: read one original PNG, apply preprocessing, save a small JPEG."""
    code, src, dst, size, clahe = task
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    if img is None:
        return code, "unreadable"
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if clahe:
        img = apply_clahe(img)
    img = letterbox_resize(img, size)
    ok = cv2.imwrite(dst, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return code, None if ok else "write failed"


def ensure_cache(tag, img_size, clahe, ids, images_dir, force=False):
    """Make sure cache/<tag>/<id>.jpg exists for every id; return the cache folder."""
    cdir = cache_dir_for(tag)
    cdir.mkdir(parents=True, exist_ok=True)
    needed = set(str(i) for i in ids)
    have = {p.stem for p in cdir.glob("*.jpg")}
    todo = sorted(needed) if force else sorted(needed - have)
    if not todo:
        return cdir
    zpath = drive_cache_zip(tag)
    if not force and zpath.is_file():
        print("[cache] extracting %s to %s ..." % (zpath.name, cdir))
        shutil.unpack_archive(str(zpath), str(cdir))
        have = {p.stem for p in cdir.glob("*.jpg")}
        todo = sorted(needed - have)
        if not todo:
            return cdir
    print("[cache] building '%s' for %d images (%dx%d, CLAHE=%s) ..." % (tag, len(todo), img_size, img_size, clahe))
    tasks = [(c, str(Path(images_dir) / (c + ".png")), str(cdir / (c + ".jpg")), int(img_size), bool(clahe)) for c in todo]
    t0 = time.time()
    errors = []
    with ThreadPoolExecutor(max_workers=int(CONFIG["NUM_WORKERS"])) as pool:
        for done, (code, err) in enumerate(pool.map(_cache_one, tasks), 1):
            if err:
                errors.append((code, err))
            if done % 500 == 0 or done == len(tasks):
                print("  %d/%d (%.0fs)" % (done, len(tasks), time.time() - t0))
    if errors:
        print("[cache] WARNING: %d images failed, e.g. %s" % (len(errors), errors[:5]))
    missing = [c for c in needed if not (cdir / (c + ".jpg")).is_file()]
    if missing:
        raise RuntimeError("Cache '%s' is incomplete: %d images missing (e.g. %s). Check the dataset folder." % (tag, len(missing), missing[:3]))
    if CONFIG.get("BACKUP_CACHE_TO_DRIVE", True):
        try:
            zpath.parent.mkdir(parents=True, exist_ok=True)
            shutil.make_archive(str(zpath.with_suffix("")), "zip", root_dir=str(cdir))
            print("[cache] backup written: %s (%.0f MB)" % (zpath, zpath.stat().st_size / 1e6))
        except Exception as exc:
            print("[cache] backup to Drive failed (not critical):", exc)
    return cdir


# %%
# 6. tf.data pipelines (augmentation on training data only) and class weights
BACKBONE_PREPROCESS = {
    "mobilenetv2": keras.applications.mobilenet_v2.preprocess_input,
    "efficientnetb0": keras.applications.efficientnet.preprocess_input,
    "efficientnetb3": keras.applications.efficientnet.preprocess_input,
}


def make_augmentation():
    """Stronger augmentation, used on training batches only."""
    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal_and_vertical"),
            keras.layers.RandomRotation(0.06, fill_mode="constant"),
            keras.layers.RandomZoom(0.12, fill_mode="constant"),
            keras.layers.RandomTranslation(0.05, 0.05, fill_mode="constant"),
            keras.layers.RandomContrast(0.15),
            keras.layers.RandomBrightness(0.08),
        ],
        name="augmentation",
    )


def _apply_flip(img, flip):
    if flip in ("h", "hv"):
        img = tf.image.flip_left_right(img)
    if flip in ("v", "hv"):
        img = tf.image.flip_up_down(img)
    return img


def _dataset_from_cache(df, cache_dir, backbone, batch_size, training, flip, seed):
    paths = [str(Path(cache_dir) / (str(code) + ".jpg")) for code in df["id_code"]]
    labels = df["diagnosis"].values.astype("int32")
    preprocess = BACKBONE_PREPROCESS[backbone]
    aug = make_augmentation() if training else None

    @tf.autograph.experimental.do_not_convert
    def _map(path, label):
        img = tf.io.read_file(path)
        img = tf.cast(tf.io.decode_jpeg(img, channels=3), tf.float32)
        if training:
            img = aug(img, training=True)
            img = tf.clip_by_value(img, 0.0, 255.0)
        img = preprocess(img)       # MobileNetV2: [-1, 1]; EfficientNet: stays 0..255 (normalization is inside the model)
        img = _apply_flip(img, flip)
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=min(len(df), 1000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def make_train_dataset(df, cache_dir, backbone, batch_size, seed=123):
    return _dataset_from_cache(df, cache_dir, backbone, batch_size, training=True, flip="none", seed=seed)


def make_eval_dataset(df, cache_dir, backbone, batch_size=16, flip="none"):
    return _dataset_from_cache(df, cache_dir, backbone, batch_size, training=False, flip=flip, seed=0)


def make_raw_eval_dataset(df, images_dir, img_size, batch_size=16, flip="none"):
    """No cache, original PNGs, resize_with_pad + MobileNetV2 preprocessing (baseline model only)."""
    paths = [str(Path(images_dir) / (str(code) + ".png")) for code in df["id_code"]]
    labels = df["diagnosis"].values.astype("int32")

    @tf.autograph.experimental.do_not_convert
    def _map(path, label):
        img = tf.io.read_file(path)
        img = tf.io.decode_png(img, channels=3)
        img = tf.image.resize_with_pad(img, img_size, img_size)
        img = keras.applications.mobilenet_v2.preprocess_input(tf.cast(img, tf.float32))
        img = _apply_flip(img, flip)
        return img, label

    return (
        tf.data.Dataset.from_tensor_slices((paths, labels))
        .map(_map, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def compute_weights(train_df, rare_boost=1.0, rare_classes=(1, 3, 4)):
    """Balanced class weights from the training split only, optionally boosted for Mild/Severe/Prolif."""
    y = train_df["diagnosis"].values.astype(int)
    w = compute_class_weight(class_weight="balanced", classes=np.array(LABELS), y=y)
    weights = {int(c): float(v) for c, v in zip(LABELS, w)}
    if rare_boost != 1.0:
        for c in rare_classes:
            weights[c] = weights[c] * float(rare_boost)
    return weights


def predict_probs(model, ds):
    return np.asarray(model.predict(ds, verbose=0), dtype=np.float32)


def tta_predict(model, ds_builder, modes):
    """Average softmax predictions over the TTA modes (original image + flips)."""
    total = None
    for mode in modes:
        probs = predict_probs(model, ds_builder(mode))
        total = probs if total is None else total + probs
    return (total / float(len(modes))).astype(np.float32)


# %%
# 7. Metrics, reports, plots
def metrics_from_probs(y_true, probs):
    """Accuracy, macro/weighted P/R/F1, per-class scores, QWK and confusion matrix."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(probs).argmax(axis=1)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f1)),
        "weighted_precision": float(wp),
        "weighted_recall": float(wr),
        "weighted_f1": float(wf1),
        "qwk": float(cohen_kappa_score(y_true, y_pred, labels=LABELS, weights="quadratic")),
        "severe_recall": float(r[3]),
        "proliferative_recall": float(r[4]),
        "per_class": [
            {"class": CLASS_NAMES[i], "precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(sup[i])}
            for i in LABELS
        ],
        "confusion_matrix": cm.astype(int).tolist(),
    }


def metrics_line(m):
    return (
        "accuracy %.2f%% | macro P/R/F1 %.3f/%.3f/%.3f | weighted P/R/F1 %.3f/%.3f/%.3f | QWK %.4f | Severe recall %.3f | Prolif recall %.3f"
        % (
            m["accuracy"] * 100, m["macro_precision"], m["macro_recall"], m["macro_f1"],
            m["weighted_precision"], m["weighted_recall"], m["weighted_f1"], m["qwk"],
            m["severe_recall"], m["proliferative_recall"],
        )
    )


def report_text(m, title):
    """Text classification report with per-class scores and the confusion matrix."""
    lines = [title, "=" * len(title), "", "n = %d" % m["n"]]
    lines.append("accuracy                         : %.4f" % m["accuracy"])
    lines.append("macro precision / recall / F1    : %.4f / %.4f / %.4f" % (m["macro_precision"], m["macro_recall"], m["macro_f1"]))
    lines.append("weighted precision / recall / F1 : %.4f / %.4f / %.4f" % (m["weighted_precision"], m["weighted_recall"], m["weighted_f1"]))
    lines.append("quadratic weighted kappa (QWK)   : %.4f" % m["qwk"])
    lines.append("Severe recall                    : %.4f" % m["severe_recall"])
    lines.append("Proliferative DR recall          : %.4f" % m["proliferative_recall"])
    lines.append("")
    lines.append("Per class: precision / recall / F1 / support")
    for c in m["per_class"]:
        lines.append("  %-18s %.4f / %.4f / %.4f / %d" % (c["class"], c["precision"], c["recall"], c["f1"], c["support"]))
    lines.append("")
    lines.append("Confusion matrix (rows = true stage, columns = predicted stage)")
    lines.append("  %-18s" % "true \\ pred" + "".join("%12s" % n for n in CLASS_NAMES))
    for i, row in enumerate(m["confusion_matrix"]):
        lines.append("  %-18s" % CLASS_NAMES[i] + "".join("%12d" % v for v in row))
    lines.append("")
    return "\n".join(lines)


def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def per_class_rows(m):
    return [[c["class"], c["support"], "%.3f" % c["precision"], "%.3f" % c["recall"], "%.3f" % c["f1"]] for c in m["per_class"]]


def cm_rows(cm):
    return [[CLASS_NAMES[i]] + ["%d" % v for v in row] for i, row in enumerate(cm)]


def save_confusion_matrix(cm, names, out_png, title, normalize=False):
    cm = np.asarray(cm, dtype=float)
    data = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(data, cmap="Blues")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, ("%.2f" % data[i, j]) if normalize else ("%d" % data[i, j]), ha="center", va="center",
                    color="white" if data[i, j] > data.max() * 0.6 else "black", fontsize=10)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted stage")
    ax.set_ylabel("True stage")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def plot_training_curves(records, out_png, title):
    if not records:
        return
    epochs = [r["epoch"] for r in records]

    def col(key):
        return [r.get(key, np.nan) for r in records]

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    ax = axes[0]
    ax.plot(epochs, col("loss"), label="train loss")
    ax.plot(epochs, col("val_loss"), label="val loss")
    ax.set_title("Loss")
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(epochs, col("accuracy"), label="train accuracy")
    ax.plot(epochs, col("val_accuracy"), label="val accuracy")
    ax.set_title("Accuracy")
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[2]
    ax.plot(epochs, col("val_macro_f1"), label="val macro F1")
    ax.plot(epochs, col("val_qwk"), label="val QWK")
    ax.plot(epochs, col("val_severe_recall"), label="val Severe recall", linestyle="--")
    ax.plot(epochs, col("val_prolif_recall"), label="val Prolif. recall", linestyle="--")
    ax.set_title("Validation metrics (selection metric = macro F1)")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    stages = [r.get("stage") for r in records]
    for i in range(1, len(records)):
        if stages[i] != stages[i - 1]:
            for a in axes:
                a.axvline(epochs[i] - 0.5, color="grey", linestyle=":", linewidth=1)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


# %%
# 8. Model builder and the validation macro-F1 callback (checkpoint + early stop)
UNFREEZE_LAYERS = {"mobilenetv2": 40, "efficientnetb0": 50, "efficientnetb3": 60}


def build_model(backbone, img_size, dropout=0.35, weights="imagenet"):
    """Base CNN (frozen) -> GlobalAveragePooling -> Dropout -> Dense(5, softmax)."""
    shape = (img_size, img_size, 3)
    if backbone == "mobilenetv2":
        base = keras.applications.MobileNetV2(input_shape=shape, include_top=False, weights=weights)
    elif backbone == "efficientnetb0":
        base = keras.applications.EfficientNetB0(input_shape=shape, include_top=False, weights=weights)
    elif backbone == "efficientnetb3":
        base = keras.applications.EfficientNetB3(input_shape=shape, include_top=False, weights=weights)
    else:
        raise ValueError("Unknown backbone: %s" % backbone)
    base.trainable = False
    inputs = keras.Input(shape=shape)
    x = base(inputs, training=False)   # keeps BatchNorm in inference mode while the base is frozen
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs)


def unfreeze_for_finetune(model, n_layers):
    """Unfreeze the last n_layers of the base model; BatchNorm layers stay frozen."""
    base = next(l for l in model.layers if isinstance(l, keras.Model))
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers[-n_layers:]:
        layer.trainable = True
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    return base


def count_trainable(model):
    return int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))


class MacroF1Checkpoint(keras.callbacks.Callback):
    """Every epoch: score the validation set, log macro F1/QWK/recall, save the model
    when validation macro F1 improves, and stop early after `patience` bad epochs."""

    def __init__(self, val_ds, y_val, ckpt_path, progress_path, stage, patience, min_delta=1e-4, epoch_offset=0, verbose=1):
        super().__init__()
        self.val_ds = val_ds
        self.y_val = y_val
        self.ckpt_path = str(ckpt_path)
        self.progress_path = str(progress_path)
        self.stage = stage
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.epoch_offset = int(epoch_offset)
        self.verbose = verbose
        self.best = -np.inf
        self.wait = 0
        self.best_epoch = None
        self.best_metrics = None
        self.records = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        probs = predict_probs(self.model, self.val_ds)
        m = metrics_from_probs(self.y_val, probs)
        logs["val_macro_f1"] = m["macro_f1"]
        logs["val_qwk"] = m["qwk"]
        logs["val_severe_recall"] = m["severe_recall"]
        logs["val_prolif_recall"] = m["proliferative_recall"]
        rec = {"stage": self.stage, "epoch": self.epoch_offset + int(epoch) + 1}
        for key in ("loss", "accuracy", "val_loss", "val_accuracy", "val_macro_f1", "val_qwk", "val_severe_recall", "val_prolif_recall"):
            if key in logs:
                try:
                    rec[key] = round(float(logs[key]), 5)
                except (TypeError, ValueError):
                    pass
        self.records.append(rec)
        if m["macro_f1"] > self.best + self.min_delta:
            self.best = m["macro_f1"]
            self.wait = 0
            self.best_epoch = self.epoch_offset + int(epoch) + 1
            self.best_metrics = m
            self.model.save(self.ckpt_path)
            msg = "improved to %.4f -> saved %s" % (self.best, Path(self.ckpt_path).name)
        else:
            self.wait += 1
            msg = "no improvement (best %.4f)" % self.best
            if self.wait >= self.patience:
                self.stop_training = True
                msg += " -> early stop"
        write_json(self.progress_path, {"stage": self.stage, "best_val_macro_f1": float(self.best), "best_epoch": self.best_epoch, "records": self.records})
        if self.verbose:
            print("    [%s] epoch %d: val_macro_f1=%.4f acc=%.4f qwk=%.4f severe_rec=%.3f prolif_rec=%.3f | %s" % (
                self.stage, self.epoch_offset + int(epoch) + 1, m["macro_f1"], m["accuracy"], m["qwk"],
                m["severe_recall"], m["proliferative_recall"], msg))


# %%
# 9. Step 1: load the saved baseline model and regenerate its confusion matrix and
# classification report on its own 733-image validation set (= our locked test set).
def find_first_existing(paths):
    for p in paths:
        if p and Path(p).is_file():
            return Path(p)
    return None


def find_file_under(root, filename, max_depth=4):
    root = Path(root)
    if not root.is_dir():
        return None
    for dirpath, dirnames, filenames in os.walk(root):
        if filename in filenames:
            return Path(dirpath) / filename
        if len(Path(dirpath).relative_to(root).parts) >= max_depth:
            dirnames[:] = []
    return None


def _strip_new_initializer_keys(obj):
    """Drop keys that newer Keras adds to initializer configs (e.g. input_axes)."""
    if isinstance(obj, dict):
        return {k: _strip_new_initializer_keys(v) for k, v in obj.items() if k not in ("input_axes", "output_axes")}
    if isinstance(obj, list):
        return [_strip_new_initializer_keys(v) for v in obj]
    return obj


def load_model_compat(path):
    """Load a .keras model, also when it was saved by a newer Keras version.

    Newer Keras (3.15) writes 'input_axes'/'output_axes' into initializer configs.
    Older Keras (3.13 on Kaggle) cannot read those keys. If the normal load fails,
    rewrite config.json without those keys into a temp .keras file and load that.
    """
    try:
        return keras.models.load_model(str(path), compile=False)
    except Exception as first_exc:
        src = Path(path)
        try:
            tmp = Path(tempfile.gettempdir()) / (src.stem + "_compat.keras")
            with zipfile.ZipFile(src) as zin:
                names = zin.namelist()
                blobs = {n: zin.read(n) for n in names}
            if "config.json" not in blobs:
                raise first_exc
            cfg = json.loads(blobs["config.json"].decode("utf-8"))
            blobs["config.json"] = json.dumps(_strip_new_initializer_keys(cfg)).encode("utf-8")
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
                for n in names:
                    zout.writestr(n, blobs[n])
            model = keras.models.load_model(str(tmp), compile=False)
            print("Loaded %s with the compatibility fix (removed unknown initializer keys)." % src.name)
            return model
        except Exception:
            raise first_exc


baseline_summary = None
if CONFIG["RUN_BASELINE_EVAL"]:
    BL_DIR = RUN_DIR / "baseline_eval"
    BL_DIR.mkdir(parents=True, exist_ok=True)
    baseline_path = find_first_existing(CONFIG["BASELINE_MODEL_CANDIDATES"])
    if baseline_path is None and Path("/kaggle/input").is_dir():
        baseline_path = find_file_under("/kaggle/input", "dr_model.keras") or find_first_existing(["/kaggle/working/dr_model.keras"])
    if baseline_path is None:
        print("Baseline model not found. Looked in:\n  " + "\n  ".join(CONFIG["BASELINE_MODEL_CANDIDATES"]))
        print("Copy dr_project/models/dr_model.keras to %s and rerun this cell to get the baseline numbers." % CONFIG["BASELINE_MODEL_CANDIDATES"][0])
        print("(On Kaggle: add dr_model.keras as a private dataset with + Add Input, or upload it to /kaggle/working, then rerun this cell.)")
    else:
        try:
            model = load_model_compat(baseline_path)
        except Exception as exc:
            print("Could not load the baseline model:", exc)
            model = None
        if model is not None:
            size = int(model.input_shape[1]) if model.input_shape[1] else int(CONFIG["BASELINE_IMG_SIZE"])
            print("Baseline model:", baseline_path)
            print("Input shape:", model.input_shape, "| output shape:", model.output_shape)
            if size != int(CONFIG["BASELINE_IMG_SIZE"]):
                print("Note: the model input size is %d; using it for the dataset." % size)
            y_test = splits["test"]["diagnosis"].values.astype(int)

            def _raw_builder(flip):
                return make_raw_eval_dataset(splits["test"], IMAGES_DIR, size, batch_size=16, flip=flip)

            plain_probs = predict_probs(model, _raw_builder("none"))
            tta_probs = tta_predict(model, _raw_builder, CONFIG["TTA_MODES"])
            m_plain = metrics_from_probs(y_test, plain_probs)
            m_tta = metrics_from_probs(y_test, tta_probs)
            baseline_summary = {
                "model_path": str(baseline_path),
                "input_size": size,
                "preprocessing": "resize_with_pad to %d + mobilenet_v2.preprocess_input (original training preprocessing)" % size,
                "eval_set": "locked test set = original validation split, %d images" % len(y_test),
                "plain_metrics": m_plain,
                "tta_metrics": m_tta,
            }
            write_json(BL_DIR / "baseline_metrics.json", baseline_summary)
            np.savez_compressed(BL_DIR / "test_probs.npz", plan=plain_probs, tta=tta_probs, y=y_test, ids=splits["test"]["id_code"].astype(str).values)
            title = "BASELINE saved model - test set (n=%d, original validation split)" % len(y_test)
            (BL_DIR / "classification_report.txt").write_text(
                report_text(m_plain, title + " - plain") + "\n\n" + report_text(m_tta, title + " - TTA"), encoding="utf-8")
            save_confusion_matrix(m_plain["confusion_matrix"], CLASS_NAMES, str(BL_DIR / "confusion_matrix.png"), title + " (plain)")
            save_confusion_matrix(m_plain["confusion_matrix"], CLASS_NAMES, str(BL_DIR / "confusion_matrix_normalized.png"), title + " (plain, row-normalized)", normalize=True)
            pd.DataFrame(m_plain["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(BL_DIR / "confusion_matrix.csv")
            print("Baseline on its %d-image validation set (plain):" % len(y_test))
            print("  " + metrics_line(m_plain))
            print("Baseline with TTA:")
            print("  " + metrics_line(m_tta))
            print("Saved to", BL_DIR)
            del model
            keras.backend.clear_session()
            gc.collect()

# %%
# 10. Experiments: train with two-stage transfer learning, checkpoint on Drive
EXPERIMENT_DEFAULTS = {
    "clahe": True,
    "rare_boost": 1.0,
    "dropout": 0.35,
    "head_lr": 1e-3,
    "finetune_lr": 5e-5,
    "unfreeze_layers": None,
    "batch_size": 16,
    "notes": "",
}
EXPERIMENTS = [
    {"name": "E0_mnv2_224_clahe", "backbone": "mobilenetv2", "img_size": 224, "clahe": True, "batch_size": 32,
     "notes": "MobileNetV2 at the old 224 size with the new recipe (keeps the old size for comparison with E1)"},
    {"name": "E1_mnv2_384_clahe", "backbone": "mobilenetv2", "img_size": 384, "clahe": True, "batch_size": 16,
     "notes": "MobileNetV2 at 384 input + CLAHE"},
    {"name": "E2_effb0_384_clahe", "backbone": "efficientnetb0", "img_size": 384, "clahe": True, "batch_size": 16,
     "notes": "EfficientNetB0 at 384 input + CLAHE"},
    {"name": "E3_effb3_384_clahe", "backbone": "efficientnetb3", "img_size": 384, "clahe": True, "batch_size": 8,
     "notes": "EfficientNetB3 at 384 input + CLAHE (batch 8 to fit a 16 GB T4)"},
]
if CONFIG.get("OVERRIDE_EXPERIMENTS"):
    EXPERIMENTS = CONFIG["OVERRIDE_EXPERIMENTS"]


def apply_defaults(exp):
    e = dict(exp)
    for k, v in EXPERIMENT_DEFAULTS.items():
        e.setdefault(k, v)
    if not e.get("unfreeze_layers"):
        e["unfreeze_layers"] = UNFREEZE_LAYERS[e["backbone"]]
    return e


def load_finished_results():
    out = []
    if EXPERIMENTS_DIR.is_dir():
        for d in sorted(EXPERIMENTS_DIR.iterdir()):
            rp = d / "result.json"
            if rp.is_file():
                out.append(read_json(rp))
    return out


def run_experiment(exp, ctx):
    """Train one experiment (stage 1 frozen head, stage 2 fine-tune) and save everything."""
    cfg = CONFIG
    exp = apply_defaults(exp)
    name = exp["name"]
    exp_dir = EXPERIMENTS_DIR / name
    result_path = exp_dir / "result.json"
    if result_path.is_file() and not cfg["FORCE_RERUN"]:
        print("[skip] %s: already finished -> %s" % (name, result_path))
        return read_json(result_path)

    exp_dir.mkdir(parents=True, exist_ok=True)
    for old in ("best_head.keras", "best_finetune.keras", "progress_head.json", "progress_finetune.json"):
        if (exp_dir / old).exists():
            (exp_dir / old).unlink()
    t0 = time.time()
    size, backbone, clahe = int(exp["img_size"]), exp["backbone"], bool(exp["clahe"])
    cdir = ensure_cache(tag_for(size, clahe), size, clahe, ctx["all_df"]["id_code"].tolist(), ctx["images_dir"])
    tr_df, va_df = ctx["splits"]["train"], ctx["splits"]["val"]
    y_val = va_df["diagnosis"].values.astype(int)
    train_ds = make_train_dataset(tr_df, cdir, backbone, exp["batch_size"], seed=cfg["SPLIT_SEED"])
    val_ds = make_eval_dataset(va_df, cdir, backbone, exp["batch_size"])
    class_weight = compute_weights(tr_df, exp["rare_boost"])
    print("\n=== %s | backbone=%s input=%d CLAHE=%s rare_boost=%.2f batch=%d ===" % (name, backbone, size, clahe, exp["rare_boost"], exp["batch_size"]))
    print("  class weights:", {k: round(v, 3) for k, v in class_weight.items()})
    print("  train images: %d | new val images: %d" % (len(tr_df), len(va_df)))

    model = build_model(backbone, size, dropout=exp["dropout"], weights=cfg["WEIGHTS"])
    print("  total params: %s" % format(model.count_params(), ","))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=exp["head_lr"]), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    head_ckpt = exp_dir / "best_head.keras"
    ft_ckpt = exp_dir / "best_finetune.keras"
    tracker_head = MacroF1Checkpoint(val_ds, y_val, head_ckpt, exp_dir / "progress_head.json", "head", cfg["PATIENCE_HEAD"], cfg["MIN_DELTA"], epoch_offset=0)
    print("  stage 1 (head only, base frozen): up to %d epochs, lr %s" % (cfg["EPOCHS_HEAD"], exp["head_lr"]))
    model.fit(train_ds, validation_data=val_ds, epochs=cfg["EPOCHS_HEAD"], class_weight=class_weight, callbacks=[tracker_head], verbose=2)
    if head_ckpt.is_file():
        model = keras.models.load_model(str(head_ckpt))

    n_unfreeze = int(exp["unfreeze_layers"])
    base = unfreeze_for_finetune(model, n_unfreeze)
    ft_epochs = int(cfg["EPOCHS_FINETUNE"])
    steps_per_epoch = int(math.ceil(len(tr_df) / float(exp["batch_size"])))
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=exp["finetune_lr"], decay_steps=max(1, steps_per_epoch * ft_epochs), alpha=0.05)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr_schedule), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    tracker_ft = MacroF1Checkpoint(val_ds, y_val, ft_ckpt, exp_dir / "progress_finetune.json", "finetune", cfg["PATIENCE_FINETUNE"], cfg["MIN_DELTA"], epoch_offset=len(tracker_head.records))
    print("  stage 2 (fine-tune): last %d base layers unfrozen, BatchNorm frozen, trainable params %s, lr %s (cosine decay), up to %d epochs" % (
        n_unfreeze, format(count_trainable(model), ","), exp["finetune_lr"], ft_epochs))
    model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs, class_weight=class_weight, callbacks=[tracker_ft], verbose=2)

    candidates = []
    if head_ckpt.is_file():
        candidates.append(("head", tracker_head.best, head_ckpt))
    if ft_ckpt.is_file():
        candidates.append(("finetune", tracker_ft.best, ft_ckpt))
    if not candidates:
        raise RuntimeError("%s: no checkpoint was saved" % name)
    best_stage, best_val_f1, best_ckpt = max(candidates, key=lambda c: c[1])

    model = load_model_compat(best_ckpt)
    val_metrics = metrics_from_probs(y_val, predict_probs(model, val_ds))
    records = list(tracker_head.records) + list(tracker_ft.records)
    pd.DataFrame(records).to_csv(exp_dir / "history.csv", index=False)
    plot_training_curves(records, str(exp_dir / "training_curves.png"), "%s (selected checkpoint: %s)" % (name, best_stage))
    save_confusion_matrix(val_metrics["confusion_matrix"], CLASS_NAMES, str(exp_dir / "val_confusion_matrix.png"), "%s - new validation set (n=%d)" % (name, len(va_df)))
    (exp_dir / "val_classification_report.txt").write_text(report_text(val_metrics, "%s - new validation set (n=%d)" % (name, len(va_df))), encoding="utf-8")

    result = {
        "name": name,
        "experiment": exp,
        "class_weight": {str(k): float(v) for k, v in class_weight.items()},
        "val_metrics": val_metrics,
        "best_stage": best_stage,
        "selected_checkpoint": str(best_ckpt),
        "head_best_val_macro_f1": float(tracker_head.best),
        "finetune_best_val_macro_f1": float(tracker_ft.best) if tracker_ft.records else None,
        "head_best_epoch": tracker_head.best_epoch,
        "finetune_best_epoch": tracker_ft.best_epoch,
        "epochs_head_run": len(tracker_head.records),
        "epochs_finetune_run": len(tracker_ft.records),
        "train_size": int(len(tr_df)),
        "val_size": int(len(va_df)),
        "duration_min": round((time.time() - t0) / 60.0, 2),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "history_csv": str(exp_dir / "history.csv"),
        "curves_png": str(exp_dir / "training_curves.png"),
    }
    write_json(result_path, result)
    print("[done] %s: %s | best stage: %s | %.1f min" % (name, metrics_line(val_metrics), best_stage, result["duration_min"]))
    del model
    keras.backend.clear_session()
    gc.collect()
    return result


def update_experiments_log():
    """Write experiments_log.csv = one row per finished experiment (validation metrics)."""
    rows = []
    for r in load_finished_results():
        e, m = r["experiment"], r["val_metrics"]
        rows.append({
            "experiment": r["name"], "backbone": e["backbone"], "img_size": e["img_size"], "clahe": e["clahe"],
            "rare_boost": e["rare_boost"], "batch_size": e["batch_size"], "unfreeze_layers": e["unfreeze_layers"],
            "epochs_head": r["epochs_head_run"], "epochs_finetune": r["epochs_finetune_run"], "duration_min": r["duration_min"],
            "val_accuracy": round(m["accuracy"], 4), "val_macro_precision": round(m["macro_precision"], 4),
            "val_macro_recall": round(m["macro_recall"], 4), "val_macro_f1": round(m["macro_f1"], 4),
            "val_weighted_precision": round(m["weighted_precision"], 4), "val_weighted_recall": round(m["weighted_recall"], 4),
            "val_weighted_f1": round(m["weighted_f1"], 4), "val_qwk": round(m["qwk"], 4),
            "val_severe_recall": round(m["severe_recall"], 4), "val_prolif_recall": round(m["proliferative_recall"], 4),
            "best_stage": r["best_stage"], "notes": e.get("notes", ""),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    df.to_csv(RUN_DIR / "experiments_log.csv", index=False)
    return df


if CONFIG["RUN_EXPERIMENTS"]:
    wanted = CONFIG.get("EXPERIMENT_NAMES")
    for exp in EXPERIMENTS:
        if wanted is not None and exp["name"] not in wanted:
            continue
        try:
            run_experiment(exp, CTX)
            update_experiments_log()
        except Exception:
            print("[error] experiment %s failed:" % exp["name"])
            traceback.print_exc()
            keras.backend.clear_session()
            gc.collect()
    # E4: the best 384+CLAHE backbone above, with stronger weights for Mild/Severe/Proliferative.
    if CONFIG.get("AUTO_E4", True) and wanted is None:
        pool = [r for r in load_finished_results() if int(r["experiment"]["img_size"]) == 384 and r["experiment"]["clahe"] and not r["name"].startswith("E4")]
        if pool:
            best = max(pool, key=lambda r: r["val_metrics"]["macro_f1"])
            b = best["experiment"]
            e4 = {"name": "E4_%s_rareboost" % b["backbone"], "backbone": b["backbone"], "img_size": 384, "clahe": True,
                  "batch_size": b["batch_size"], "rare_boost": 1.4,
                  "notes": "Best 384+CLAHE backbone (%s) with class weights x1.4 for Mild, Severe, Proliferative" % best["name"]}
            try:
                run_experiment(e4, CTX)
                update_experiments_log()
            except Exception:
                print("[error] E4 failed:")
                traceback.print_exc()
                keras.backend.clear_session()
                gc.collect()
    print("\nExperiment log (validation metrics):")
    print(update_experiments_log().to_string(index=False) if load_finished_results() else "No finished experiments yet.")

# %%
# 11. Final stage: TTA, greedy ensemble chosen on the NEW VALIDATION SET only,
# then ONE evaluation on the locked test set (733 images).
def greedy_ensemble(val_probs, y_val, max_members):
    """Caruana-style greedy selection with replacement, maximising val macro F1."""
    names = sorted(val_probs.keys())
    chosen = []
    cur = None
    steps = []
    for _ in range(int(max_members)):
        best_name, best_score, best_probs = None, -np.inf, None
        for n in names:
            cand = val_probs[n] if cur is None else (cur * len(chosen) + val_probs[n]) / float(len(chosen) + 1)
            score = metrics_from_probs(y_val, cand)["macro_f1"]
            if score > best_score:
                best_name, best_score, best_probs = n, score, cand
        chosen.append(best_name)
        cur = best_probs
        steps.append({"members": list(chosen), "val_macro_f1": float(best_score)})
    best = max(steps, key=lambda s: s["val_macro_f1"])
    members = best["members"]
    weights = {n: members.count(n) / float(len(members)) for n in sorted(set(members))}
    return {"members": sorted(set(members)), "weights": weights, "val_macro_f1": best["val_macro_f1"], "steps": steps}


def flat_metrics(m, tta):
    return {
        "tta": bool(tta),
        "accuracy": m["accuracy"],
        "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"],
        "weighted_precision": m["weighted_precision"], "weighted_recall": m["weighted_recall"], "weighted_f1": m["weighted_f1"],
        "qwk": m["qwk"], "severe_recall": m["severe_recall"], "proliferative_recall": m["proliferative_recall"],
        "mild_f1": m["per_class"][1]["f1"], "severe_f1": m["per_class"][3]["f1"], "prolif_f1": m["per_class"][4]["f1"],
    }


def write_report_md(final_dir, results, sel, baseline):
    lines = []
    lines.append("# Improved diabetic-retinopathy training - results report")
    lines.append("")
    lines.append("Auto-generated by the notebook on %s. Every number below was computed by this run." % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    lines.append("")
    lines.append("## 1. Data protocol")
    lines.append("- Labelled APTOS 2019 images: 3662 (`train.csv`).")
    lines.append("- Locked TEST set: 733 images = the old validation split (`test_size=0.2, random_state=42, stratify`). Used once, in the final stage.")
    lines.append("- New TRAIN (%d) / VAL (%d): the old 2929 training images split again (15%% val, stratified). Early stopping, checkpoints and ensemble choice use ONLY the new validation set." % (len(CTX["splits"]["train"]), len(CTX["splits"]["val"])))
    lines.append("- No image id appears in two sets (asserted in code). Split CSVs are in `splits/`.")
    lines.append("")
    lines.append("## 2. Baseline: saved model, original preprocessing (step 1)")
    if baseline:
        lines.append("")
        lines.append("Model `%s`, input %d px, test set = %d images." % (baseline["model_path"], baseline["input_size"], baseline["plain_metrics"]["n"]))
        lines.append("")
        lines.append("- Plain: " + metrics_line(baseline["plain_metrics"]))
        lines.append("- TTA  : " + metrics_line(baseline["tta_metrics"]))
        lines.append("")
        lines.append("Per-class (plain):")
        lines.append("")
        lines.append(md_table(["class", "support", "precision", "recall", "F1"], per_class_rows(baseline["plain_metrics"])))
        lines.append("")
        lines.append("Confusion matrix (plain; rows = true, columns = predicted):")
        lines.append("")
        lines.append(md_table(["true \\ pred"] + CLASS_NAMES, cm_rows(baseline["plain_metrics"]["confusion_matrix"])))
    else:
        lines.append("")
        lines.append("Baseline model was not found on Drive, so baseline numbers were not recomputed in this run.")
    lines.append("")
    lines.append("## 3. Experiments on the new validation set (%d images)" % len(CTX["splits"]["val"]))
    lines.append("")
    rows = []
    for r in sorted(results, key=lambda x: x["val_metrics"]["macro_f1"], reverse=True):
        e, m = r["experiment"], r["val_metrics"]
        rows.append([r["name"], e["backbone"], e["img_size"], e["clahe"], e["rare_boost"],
                     "%d+%d" % (r["epochs_head_run"], r["epochs_finetune_run"]),
                     "%.2f%%" % (m["accuracy"] * 100), "%.4f" % m["macro_f1"], "%.4f" % m["weighted_f1"], "%.4f" % m["qwk"],
                     "%.3f" % m["severe_recall"], "%.3f" % m["proliferative_recall"], "%.1f" % r["duration_min"]])
    lines.append(md_table(["experiment", "backbone", "input", "CLAHE", "rare boost", "epochs h+f", "val acc", "val macro F1", "val wF1", "val QWK", "Severe rec", "Prolif rec", "min"], rows))
    lines.append("")
    lines.append("`epochs h+f` = epochs run in the head stage + fine-tune stage. Best checkpoint = highest validation macro F1.")
    lines.append("")
    lines.append("## 4. Final comparison on the locked test set (%d images; one evaluation; choices made on val only)" % len(CTX["splits"]["test"]))
    lines.append("")
    rows = []
    if baseline:
        for label, mm in (("baseline (plain)", baseline["plain_metrics"]), ("baseline (TTA)", baseline["tta_metrics"])):
            rows.append([label, "%.2f%%" % (mm["accuracy"] * 100),
                         "%.3f/%.3f/%.3f" % (mm["macro_precision"], mm["macro_recall"], mm["macro_f1"]),
                         "%.3f/%.3f/%.3f" % (mm["weighted_precision"], mm["weighted_recall"], mm["weighted_f1"]),
                         "%.4f" % mm["qwk"], "%.3f" % mm["severe_recall"], "%.3f" % mm["proliferative_recall"]])
    for n in sorted(sel["all_models_test_tta"]):
        m = sel["all_models_test_tta"][n]
        rows.append([n + " (TTA)", "%.2f%%" % (m["accuracy"] * 100),
                     "%.3f/%.3f/%.3f" % (m["macro_precision"], m["macro_recall"], m["macro_f1"]),
                     "%.3f/%.3f/%.3f" % (m["weighted_precision"], m["weighted_recall"], m["weighted_f1"]),
                     "%.4f" % m["qwk"], "%.3f" % m["severe_recall"], "%.3f" % m["proliferative_recall"]])
    if sel["chosen_is_ensemble"]:
        m = sel["chosen_test"]
        rows.append(["ENSEMBLE (TTA) - chosen", "%.2f%%" % (m["accuracy"] * 100),
                     "%.3f/%.3f/%.3f" % (m["macro_precision"], m["macro_recall"], m["macro_f1"]),
                     "%.3f/%.3f/%.3f" % (m["weighted_precision"], m["weighted_recall"], m["weighted_f1"]),
                     "%.4f" % m["qwk"], "%.3f" % m["severe_recall"], "%.3f" % m["proliferative_recall"]])
    lines.append(md_table(["model", "accuracy", "macro P/R/F1", "weighted P/R/F1", "QWK", "Severe recall", "Prolif recall"], rows))
    lines.append("")
    lines.append("## 5. Chosen final result")
    lines.append("")
    lines.append("- Chosen on validation only: **%s**" % sel["chosen"])
    lines.append("- Test: " + metrics_line(sel["chosen_test"]))
    if sel["chosen_is_ensemble"]:
        lines.append("- Ensemble members and weights: " + ", ".join("%s x%.2f" % (k, v) for k, v in sel["ensemble_members_weights"].items()))
    lines.append("- Best single model file: `final/best_single_model.keras` (experiment %s)" % sel["best_single_on_val"])
    best_exp = next(r["experiment"] for r in results if r["name"] == sel["best_single_on_val"])
    lines.append("- Best single experiment settings: " + ", ".join("%s=%s" % (k, best_exp.get(k)) for k in ("backbone", "img_size", "clahe", "rare_boost", "dropout", "head_lr", "finetune_lr", "unfreeze_layers", "batch_size")))
    lines.append("")
    lines.append("Per-class, chosen model on test (TTA):")
    lines.append("")
    lines.append(md_table(["class", "support", "precision", "recall", "F1"], per_class_rows(sel["chosen_test"])))
    lines.append("")
    lines.append("Confusion matrix, chosen model on test (rows = true, columns = predicted):")
    lines.append("")
    lines.append(md_table(["true \\ pred"] + CLASS_NAMES, cm_rows(sel["chosen_test"]["confusion_matrix"])))
    lines.append("")
    lines.append("## 6. Target check (chosen model, test set)")
    acc, mf1 = sel["chosen_test"]["accuracy"], sel["chosen_test"]["macro_f1"]
    lines.append("- Accuracy >= 85%%: %s (%.2f%%)" % ("REACHED" if acc >= 0.85 else "NOT reached", acc * 100))
    lines.append("- Macro F1 >= 0.75: %s (%.4f)" % ("REACHED" if mf1 >= 0.75 else "NOT reached", mf1))
    lines.append("")
    lines.append("## 7. Remaining weaknesses (auto-generated from the numbers above; review by hand)")
    per = sorted(sel["chosen_test"]["per_class"], key=lambda c: c["f1"])
    lines.append("- Weakest classes by F1 on test: " + ", ".join("%s (F1 %.3f, recall %.3f, n=%d)" % (c["class"], c["f1"], c["recall"], c["support"]) for c in per[:2]) + ".")
    lines.append("- Severe recall %.3f, Proliferative recall %.3f. Small classes in the test set (No DR 361, Mild 74, Moderate 200, Severe 39, Proliferative 59) remain the main source of errors." % (sel["chosen_test"]["severe_recall"], sel["chosen_test"]["proliferative_recall"]))
    lines.append("- Validation macro F1 of the chosen model: %.4f; test macro F1: %.4f (difference %+.4f)." % (sel["chosen_val_tta"]["macro_f1"], mf1, sel["chosen_val_tta"]["macro_f1"] - mf1))
    lines.append("- One test set only (733 images from APTOS 2019); no external dataset was used.")
    lines.append("- The baseline model chose its best epoch on the same 733 images that are now the test set, so its test numbers are slightly optimistic; the improved models never saw these images before the final step.")
    lines.append("")
    lines.append("## 8. Using the result in the Streamlit app")
    lines.append("- Best single model: `final/best_single_model.keras`; image size and preprocessing are listed in `final/final_selection.json`.")
    if int(best_exp["img_size"]) != 224 or not best_exp["clahe"]:
        lines.append("- The app in `dr_project` currently resizes to 224 px and does not apply CLAHE. Update `utils.py`/`gradcam.py` to the image size and CLAHE setting above before using this model in the app, otherwise the app predictions will not match this report.")
    else:
        lines.append("- The app preprocessing (224 px, no CLAHE, letterbox resize, mobilenet_v2.preprocess_input) matches this model.")
    lines.append("")
    (final_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_final_stage():
    final_dir = RUN_DIR / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = RUN_DIR / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    results = load_finished_results()
    if not results:
        print("No finished experiments. Run the experiments cell first.")
        return None
    y_val = splits["val"]["diagnosis"].values.astype(int)
    y_test = splits["test"]["diagnosis"].values.astype(int)
    modes = CONFIG["TTA_MODES"]

    val_probs, test_probs, test_plain = {}, {}, {}
    for r in results:
        e, name = r["experiment"], r["name"]
        print("[predict] %s (TTA %s) ..." % (name, modes))
        model = load_model_compat(r["selected_checkpoint"])
        cdir = cache_dir_for(tag_for(e["img_size"], e["clahe"]))

        def _builder(df, e=e, cdir=cdir):
            return lambda flip: make_eval_dataset(df, cdir, e["backbone"], e["batch_size"], flip=flip)

        val_probs[name] = tta_predict(model, _builder(splits["val"]), modes)
        test_probs[name] = tta_predict(model, _builder(splits["test"]), modes)
        test_plain[name] = predict_probs(model, _builder(splits["test"])("none"))
        np.savez_compressed(pred_dir / (name + "_val_tta.npz"), probs=val_probs[name], y=y_val, ids=splits["val"]["id_code"].astype(str).values)
        np.savez_compressed(pred_dir / (name + "_test_tta.npz"), probs=test_probs[name], y=y_test, ids=splits["test"]["id_code"].astype(str).values)
        del model
        keras.backend.clear_session()
        gc.collect()
        print("  test (TTA): " + metrics_line(metrics_from_probs(y_test, test_probs[name])))

    val_tta_m = {n: metrics_from_probs(y_val, p) for n, p in val_probs.items()}
    test_tta_m = {n: metrics_from_probs(y_test, p) for n, p in test_probs.items()}
    test_plain_m = {n: metrics_from_probs(y_test, p) for n, p in test_plain.items()}

    best_single = max(val_tta_m, key=lambda n: val_tta_m[n]["macro_f1"])
    single_val_f1 = val_tta_m[best_single]["macro_f1"]
    ens = greedy_ensemble(val_probs, y_val, CONFIG["ENSEMBLE_MAX_MEMBERS"])
    use_ensemble = ens["val_macro_f1"] >= single_val_f1 + float(CONFIG["ENSEMBLE_MIN_GAIN"])

    if use_ensemble:
        chosen_name = "ensemble"
        chosen_val_m = metrics_from_probs(y_val, sum(w * val_probs[n] for n, w in ens["weights"].items()))
        chosen_test_m = metrics_from_probs(y_test, sum(w * test_probs[n] for n, w in ens["weights"].items()))
    else:
        chosen_name = best_single
        chosen_val_m = val_tta_m[best_single]
        chosen_test_m = test_tta_m[best_single]

    baseline = None
    bl_path = RUN_DIR / "baseline_eval" / "baseline_metrics.json"
    if bl_path.is_file():
        baseline = read_json(bl_path)

    selection = {
        "chosen": chosen_name,
        "chosen_is_ensemble": bool(use_ensemble),
        "ensemble_members_weights": ens["weights"] if use_ensemble else None,
        "ensemble_val_macro_f1": ens["val_macro_f1"],
        "ensemble_steps": ens["steps"],
        "best_single_on_val": best_single,
        "best_single_val_tta_macro_f1": single_val_f1,
        "selection_metric": "macro F1 on the new validation set (%d images); the test set is not used for any choice" % len(y_val),
        "chosen_val_tta": chosen_val_m,
        "chosen_test": chosen_test_m,
        "all_models_val_tta": val_tta_m,
        "all_models_test_tta": test_tta_m,
        "all_models_test_plain": test_plain_m,
        "baseline": baseline,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(final_dir / "final_selection.json", selection)

    best_single_res = next(r for r in results if r["name"] == best_single)
    shutil.copy2(best_single_res["selected_checkpoint"], final_dir / "best_single_model.keras")
    if Path(best_single_res["curves_png"]).is_file():
        shutil.copy2(best_single_res["curves_png"], final_dir / "training_curves_best_single.png")

    title = "Final chosen model (%s) - locked test set (n=%d)" % (chosen_name, len(y_test))
    save_confusion_matrix(chosen_test_m["confusion_matrix"], CLASS_NAMES, str(final_dir / "test_confusion_matrix.png"), title)
    save_confusion_matrix(chosen_test_m["confusion_matrix"], CLASS_NAMES, str(final_dir / "test_confusion_matrix_normalized.png"), title + ", row-normalized", normalize=True)
    pd.DataFrame(chosen_test_m["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(final_dir / "test_confusion_matrix.csv")
    (final_dir / "test_classification_report.txt").write_text(report_text(chosen_test_m, title), encoding="utf-8")

    rows = []
    if baseline:
        for label, mm in (("baseline_plain", baseline["plain_metrics"]), ("baseline_TTA", baseline["tta_metrics"])):
            rows.append({"model": label, **flat_metrics(mm, tta=("TTA" in label))})
    for n in sorted(test_plain_m):
        rows.append({"model": n, **flat_metrics(test_plain_m[n], tta=False)})
        rows.append({"model": n, **flat_metrics(test_tta_m[n], tta=True)})
    if use_ensemble:
        rows.append({"model": "ensemble (TTA)", **flat_metrics(chosen_test_m, tta=True)})
    pd.DataFrame(rows).to_csv(final_dir / "final_comparison_test.csv", index=False)

    write_report_md(final_dir, results, selection, baseline)
    print("\nChosen on validation: %s" % chosen_name)
    print("Chosen test result: " + metrics_line(chosen_test_m))
    print("Report:", final_dir / "REPORT.md")
    return selection


if CONFIG["RUN_FINAL_STAGE"]:
    final_selection = run_final_stage()

# %%
# Final step: pack the results into one zip file for download
import zipfile

if IN_KAGGLE:
    zip_path = Path("/kaggle/working/improved_runs.zip")
else:
    zip_path = RUN_DIR.parent / (RUN_DIR.name + ".zip")
if zip_path.exists():
    zip_path.unlink()
n_files = 0
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(RUN_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(RUN_DIR)
        if rel.parts and rel.parts[0] == "cache":
            continue  # image cache is rebuilt automatically; skip it to keep the zip small
        zf.write(p, arcname=str(Path(RUN_DIR.name) / rel))
        n_files += 1
print("Saved", zip_path, "(%.1f MB, %d files)" % (zip_path.stat().st_size / 1e6, n_files))
if IN_KAGGLE:
    print("On Kaggle: open the Output panel on the right, click the refresh icon, click the three dots on improved_runs.zip, then Download.")

# %% [markdown]
# ## Done - what to download
#
# **Google Colab:** everything is in `MyDrive/DR_Project/improved_runs/` on Drive.
#
# **Kaggle:** everything is in `/kaggle/working/improved_runs/`, and the last cell packs
# the same files into `/kaggle/working/improved_runs.zip`. In the notebook, open the
# **Output** panel on the right (refresh it), click the three dots on
# `improved_runs.zip`, and click **Download**. The image cache is not in the zip.
#
# Contents:
#
# | File / folder | What it is |
# | --- | --- |
# | `final/REPORT.md` | Full results: protocol, baseline, experiment table, test comparison, target check, weaknesses. |
# | `final/final_selection.json` | Chosen model (single or ensemble), members/weights, input size, CLAHE setting, all metrics. |
# | `final/best_single_model.keras` | Best single model file. |
# | `final/test_confusion_matrix.png` (+ `.csv`, `_normalized.png`) | Confusion matrix on the locked test set (once, at the end). |
# | `final/test_classification_report.txt` | Per-class precision/recall/F1/support and accuracy, macro/weighted F1, QWK. |
# | `final/training_curves_best_single.png` | Training curves of the best single model (from `experiments/<name>/training_curves.png`). |
# | `experiments_log.csv` | Every experiment against each other (validation metrics). |
# | `experiments/<name>/` | Checkpoints (`best_head.keras`, `best_finetune.keras`), `result.json`, `history.csv`, curves, validation report. |
# | `baseline_eval/` | Step 1: regenerated confusion matrix + classification report of the saved model. |
# | `splits/` | Fixed train/val/test CSVs (id_code, diagnosis). |
#
# Download `improved_runs` (or `improved_runs.zip`) and copy it into the project
# (`dr_project/report/` or the project root) so the report and the model can be
# linked to the Streamlit app and the final project note.
