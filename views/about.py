"""About page: what RetinaScan does and what it cannot do."""

import streamlit as st

import ui_helpers as ui
import utils


def render():
    st.markdown(
        '<div class="rs-page-head"><div class="rs-h1">About</div>'
        '<div class="rs-sub">What RetinaScan does and what it cannot do.</div></div>',
        unsafe_allow_html=True,
    )

    st.write(
        "RetinaScan is a screening aid prototype. It reads one retinal fundus photo "
        "(a photo of the back of the eye) and gives an estimated diabetic retinopathy "
        "stage. It also shows the probability for each of the five stages and a "
        "heatmap of the image areas that had the most influence on the result."
    )

    st.markdown("#### How it works")
    st.markdown(
        "1. The image is enhanced (CLAHE contrast boost) and resized to fit a "
        "384 x 384 px square.\n"
        "2. A trained EfficientNetB0 image model gives one probability for each "
        "stage. It was trained on the public APTOS 2019 fundus image dataset.\n"
        "3. The stage with the highest probability is shown as the result, with "
        "its confidence.\n"
        "4. Grad-CAM makes a heatmap. Red areas had the most influence on that "
        "result."
    )

    st.markdown("#### The five stages")
    for name in utils.CLASS_NAMES:
        st.markdown("- **%s**: %s" % (name, _STAGE_TEXT.get(name, "")))

    st.markdown("#### Limitations")
    st.markdown(
        "- **Not a medical device.** RetinaScan does not give a diagnosis. "
        "Its result can be wrong.\n"
        "- **Check every result with a doctor.** The model can miss early or "
        "severe disease. Always consult a qualified doctor for any eye problem.\n"
        "- **One dataset only.** The model was trained on APTOS 2019 images. "
        "Photos from other cameras or hospitals may look different.\n"
        "- **Blurry or dark photos were not tested.** Use one clear, well-lit "
        "fundus photo for each analysis.\n"
        "- **The heatmap is an explanation aid, not a medical finding.**\n"
        "- **History is kept for this session only.** It is cleared when you "
        "close or reload the page."
    )

    st.markdown('<div class="rs-note">%s</div>' % ui.DISCLAIMER, unsafe_allow_html=True)


_STAGE_TEXT = {
    "No DR": "no signs of diabetic retinopathy.",
    "Mild": "a few small spots (microaneurysms) only.",
    "Moderate": "more changes in the small blood vessels.",
    "Severe": "many changes; high risk of vision loss.",
    "Proliferative DR": "new, fragile blood vessels grow. Urgent care is needed.",
}
