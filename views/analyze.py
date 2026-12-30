"""Analyze page: upload card (empty state) and result dashboard."""

from datetime import datetime
from html import escape

import numpy as np
import streamlit as st

import pdf_report
import ui_helpers as ui
import utils
from gradcam import make_gradcam_heatmap, overlay_gradcam


def render():
    result = st.session_state.get("result")
    if result is None:
        _render_empty()
    else:
        _render_result(result)


# ---------------------------------------------------------------------------
# Empty state: upload card
# ---------------------------------------------------------------------------
def _render_empty():
    with st.container(key="upload_card"):
        st.markdown(
            '<div class="rs-upload-title">Upload a retinal fundus image</div>'
            '<div class="rs-upload-hint">JPG or PNG. One clear colour photo of the back of the eye.</div>',
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Upload a retinal fundus image",
            type=["jpg", "jpeg", "png"],
            key="uploader",
            label_visibility="collapsed",
        )
        error_box = st.empty()
        clicked = st.button("Analyze", type="primary", key="analyze_btn")

    if not clicked:
        return

    if uploaded is None:
        error_box.error("Choose a JPG or PNG image first.")
        return

    with st.spinner("Analyzing the image..."):
        error = _analyze(uploaded.getvalue(), uploaded.name)
    if error:
        error_box.error(error)
        return
    st.rerun()


def _analyze(raw_bytes, name):
    """Run the model and Grad-CAM, then store the result. Returns an error text or None."""
    try:
        img_rgb = utils.decode_image(raw_bytes)
    except ValueError as exc:
        return str(exc)

    model, error = ui.get_model()
    if model is None:
        return error

    try:
        img_array = utils.preprocess_image(img_rgb)
        probs = np.asarray(model.predict(img_array, verbose=0)[0], dtype=np.float32)
    except Exception:  # noqa: BLE001 - show a friendly message
        return "The analysis failed for this image. Please try another image."

    if probs.shape[0] != len(utils.CLASS_NAMES) or not np.all(np.isfinite(probs)):
        return (
            "The model returned an unexpected output. "
            "Check that the saved model is a 5-class model."
        )

    class_index = int(np.argmax(probs))
    stage = utils.CLASS_NAMES[class_index]
    confidence = float(probs[class_index])

    try:
        heatmap = make_gradcam_heatmap(model, img_array, class_index)
    except Exception:  # noqa: BLE001 - result is still shown without heatmap
        heatmap = None

    when = datetime.now().strftime("%d %b %Y, %H:%M")
    # The heatmap is stored once here, so the page and the PDF report reuse it.
    st.session_state["result"] = {
        "image": img_rgb,
        "name": name,
        "probs": probs,
        "stage": stage,
        "confidence": confidence,
        "heatmap": heatmap,
        "time": when,
    }

    history = st.session_state.setdefault("history", [])
    history.insert(
        0,
        {
            "thumb": ui.thumb_data_uri(img_rgb),
            "stage": stage,
            "confidence": confidence,
            "time": when,
        },
    )
    del history[50:]
    return None


# ---------------------------------------------------------------------------
# Result dashboard
# ---------------------------------------------------------------------------
def _reset():
    st.session_state.pop("result", None)


def _render_result(result):
    stage = result["stage"]
    confidence = result["confidence"]
    probs = result["probs"]
    img_rgb = result["image"]
    heatmap = result["heatmap"]

    st.markdown(
        '<div class="rs-page-head"><div class="rs-h1">Analyze</div>'
        '<div class="rs-sub">%s &middot; %s</div></div>'
        % (escape(result["name"]), escape(result["time"])),
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.05, 1], gap="large")

    # Left: image with Original / Heatmap toggle and opacity slider.
    with left:
        with st.container(key="image_card"):
            if heatmap is not None:
                mode = (
                    st.segmented_control(
                        "View",
                        ["Original", "Heatmap"],
                        default="Original",
                        key="view_mode",
                        label_visibility="collapsed",
                    )
                    or "Original"
                )
            else:
                mode = "Original"

            if mode == "Heatmap" and heatmap is not None:
                opacity = st.slider(
                    "Heatmap opacity", 0, 100, 55, 5, format="%d%%", key="heat_alpha"
                )
                shown = overlay_gradcam(img_rgb, heatmap, alpha=opacity / 100.0)
            else:
                shown = img_rgb

            st.image(shown, width="stretch")

            if heatmap is None:
                st.caption("The heatmap is not available for this image.")
            elif mode == "Heatmap":
                st.caption(
                    "Red areas had the most influence on the predicted stage. "
                    "The heatmap is an explanation aid, not a medical finding."
                )

    # Right: three cards and the action buttons.
    with right:
        with st.container(key="card_stage"):
            st.markdown(_stage_card_html(stage, confidence), unsafe_allow_html=True)

        with st.container(key="card_probs"):
            st.markdown(_probs_html(probs, stage), unsafe_allow_html=True)

        with st.container(key="card_guidance"):
            st.markdown(_guidance_html(stage), unsafe_allow_html=True)

        with st.container(key="result_actions"):
            pdf_bytes, pdf_name = _report_pdf(result)
            col_a, col_b = st.columns(2)
            with col_a:
                st.download_button(
                    "Download report",
                    data=pdf_bytes,
                    file_name=pdf_name,
                    mime="application/pdf",
                    key="dl_report",
                    type="primary",
                    width="stretch",
                )
            with col_b:
                st.button(
                    "Analyze another image",
                    key="new_image",
                    on_click=_reset,
                    width="stretch",
                )


def _report_pdf(result):
    """Build the PDF report bytes for the current heatmap opacity.

    The PDF is cached in the stored result and rebuilt only when the
    opacity changes, so normal reruns do not rebuild it.
    """
    opacity = int(st.session_state.get("heat_alpha", 55))
    cache = result.get("pdf")
    if cache and cache.get("opacity") == opacity:
        return cache["bytes"], cache["file_name"]
    pdf_bytes, file_name = pdf_report.build_report(result, opacity=opacity)
    result["pdf"] = {"opacity": opacity, "bytes": pdf_bytes, "file_name": file_name}
    return pdf_bytes, file_name


def _stage_card_html(stage, confidence):
    style = ui.stage_style(stage)
    return (
        '<div class="rs-label">Predicted stage</div>'
        '<div class="rs-stage-row"><span class="rs-badge" style="background:%s;color:%s">'
        '<span class="rs-dot" style="background:%s"></span>%s</span></div>'
        '<div class="rs-conf"><span class="rs-conf-value">%.1f%%</span>'
        '<span class="rs-conf-cap">confidence</span></div>'
    ) % (style["bg"], style["fg"], style["dot"], escape(stage), confidence * 100.0)


def _probs_html(probs, stage):
    rows = []
    for name, prob in zip(utils.CLASS_NAMES, probs):
        style = ui.stage_style(name)
        percent = float(prob) * 100.0
        width = min(max(percent, 0.0), 100.0)
        predicted = " rs-pred" if name == stage else ""
        rows.append(
            '<div class="rs-bar-row%s">'
            '<span class="rs-bar-label">%s</span>'
            '<div class="rs-bar-track"><div class="rs-bar-fill" style="width:%.1f%%;background:%s"></div></div>'
            '<span class="rs-bar-val">%.1f%%</span></div>'
            % (predicted, escape(name), width, style["dot"], percent)
        )
    return (
        '<div class="rs-label">Class probabilities</div>'
        '<div class="rs-bars">' + "".join(rows) + "</div>"
    )


def _guidance_html(stage):
    advice = utils.get_advice(stage)
    return (
        '<div class="rs-label">Guidance</div>'
        '<div class="rs-g-text">%s</div>'
        '<div class="rs-g-meta"><span>Suggested timing</span><b>%s</b></div>'
        '<div class="rs-g-meta"><span>Who to see</span><b>%s</b></div>'
        '<div class="rs-g-disclaimer">%s</div>'
    ) % (
        escape(advice["advice"]),
        escape(advice["timing"]),
        escape(advice["specialist"]),
        escape(ui.DISCLAIMER),
    )
