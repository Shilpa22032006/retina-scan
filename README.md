# AI-Based Early Detection of Diabetic Retinopathy Using Retinal Fundus Images

Educational screening-support prototype for a college mini-project.
It predicts a diabetic retinopathy stage from a retinal fundus image, shows the
class probabilities, a Grad-CAM heatmap, referral guidance and a sample hospital list.

> **Disclaimer:** Educational screening-support prototype. Not a medical diagnosis.
> Please consult a qualified doctor.

## Project structure

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit user interface. |
| `utils.py` | Settings, thresholds, preprocessing, quality check, referral advice, hospitals loader. |
| `gradcam.py` | Grad-CAM heatmap generation for the MobileNetV2 model. |
| `data/hospitals.csv` | Sample hospitals list (placeholder rows). Columns: `name, city, type, website`. |
| `models/dr_model.keras` | Trained Keras model file (you must place it here). |
| `requirements.txt` | Python packages needed by the app. |

## Requirements

- Python 3.11
- The trained model at `models/dr_model.keras`.
  It must take 224x224 RGB input and give a softmax output over 5 classes:
  0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative DR.

## How to run

Open a terminal in this folder (`dr_project`) and run:

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser. It runs on a normal laptop CPU.

## How the prediction works

1. The uploaded image is decoded and converted to RGB.
2. It is resized to 224x224 with the aspect ratio kept (black padding added), then
   `mobilenet_v2.preprocess_input` scales the pixels to about -1..1.
3. The model gives probabilities for the 5 classes. The highest one is the
   predicted stage and its probability is the confidence.

The model is loaded once with `st.cache_resource`.

## Tunable settings (`utils.py`)

| Constant | Default | Meaning |
| --- | --- | --- |
| `MIN_IMAGE_SIDE` | 224 | Minimum shorter side of the image, in pixels. |
| `BLUR_THRESHOLD` | 60.0 | Variance of Laplacian. Lower values are flagged as blurry. |
| `DARK_THRESHOLD` | 35.0 | Mean brightness below this is too dark. |
| `BRIGHT_THRESHOLD` | 225.0 | Mean brightness above this is too bright. |
| `CONFIDENCE_THRESHOLD` | 0.5 | Below this the result is marked uncertain. |

## How to test the app with 3 sample images

Use fundus images from your training or test data (for example the APTOS or
Kaggle diabetic retinopathy test folders). Do not use ordinary eye or face photos
as "valid" examples.

1. **Good fundus image** (clear, not too dark, at least 224 pixels on the
   shorter side): the quality check passes, the app shows a stage, confidence,
   the bar chart, the recommendation with a coloured badge, a "Find ... near me"
   button (hidden for No DR), a Grad-CAM overlay and the sample hospitals table.
2. **Poor quality fundus image** (blurry or very dark photo): the quality check
   shows a warning with the reasons. The app still continues and shows the
   result.
3. **Invalid input** (an ordinary photo of a face, or a renamed text file):
   the app should never crash. A corrupt file shows a friendly error. An ordinary
   photo may give an unreliable result or a low-confidence warning, which
   shows why valid fundus images are needed.

To test a missing model file, rename `models/dr_model.keras` and reload: the app
shows a friendly message and does not crash.
