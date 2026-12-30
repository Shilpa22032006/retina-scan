"""PDF report builder for RetinaScan (A4, fpdf2).

The report shows the uploaded image, the Grad-CAM overlay at the current
opacity, the predicted stage, the five class probabilities, the guidance note
and the disclaimer. No training or model performance numbers are included.
"""

from datetime import datetime
from io import BytesIO

from fpdf import FPDF
from PIL import Image

import ui_helpers as ui
import utils
from gradcam import overlay_gradcam

# Page geometry (mm, A4 portrait).
PAGE_W = 210.0
PAGE_H = 297.0
MARGIN = 18.0
CONTENT_W = PAGE_W - 2 * MARGIN  # 174 mm
BOTTOM = PAGE_H - MARGIN

# Colours (teal accent, plus the app's neutral greys).
ACCENT = (14, 124, 134)
INK = (17, 24, 39)
BODY = (55, 65, 81)
MUTED = (107, 114, 128)
LINE = (230, 232, 236)
TRACK = (241, 243, 245)

# Image block: two cells side by side.
GAP = 8.0
CELL_W = (CONTENT_W - GAP) / 2.0  # 83 mm
IMG_MAX_H = 80.0


def _safe(text):
    """Keep text writable with the built-in Helvetica font."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def _hex_rgb(value, fallback):
    """Turn '#RRGGBB' into an (r, g, b) tuple."""
    value = str(value).lstrip("#")
    try:
        return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
    except (ValueError, IndexError):
        return fallback


def _to_pil(img_rgb):
    return Image.fromarray(img_rgb).convert("RGB")


def _section(pdf, y, title):
    """Draw a small uppercase section label and return the next y."""
    pdf.set_xy(MARGIN, y)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(*MUTED)
    pdf.cell(CONTENT_W, 4, _safe(title.upper()), align="L")
    return y + 6.5


def _fit(img_rgb, box_w, box_h):
    """Fit an image inside a box without stretching. Returns (w, h) in mm."""
    height, width = img_rgb.shape[:2]
    scale = min(box_w / float(width), box_h / float(height))
    return width * scale, height * scale


def _draw_image(pdf, img_rgb, x, y, w, h):
    pdf.image(_to_pil(img_rgb), x=x, y=y, w=w, h=h)
    pdf.set_draw_color(*LINE)
    pdf.set_line_width(0.3)
    pdf.rect(x, y, w, h, style="D")


def _draw_placeholder(pdf, x, y, w, h, text):
    pdf.set_fill_color(250, 251, 252)
    pdf.set_draw_color(*LINE)
    pdf.set_line_width(0.3)
    pdf.rect(x, y, w, h, style="DF", round_corners=True, corner_radius=2)
    pdf.set_xy(x, y + h / 2.0 - 2.5)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*MUTED)
    pdf.cell(w, 5, _safe(text), align="C")


def _draw_header(pdf, result):
    # App name on the left, report tag on the right.
    pdf.set_xy(MARGIN, 15)
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(*ACCENT)
    pdf.cell(80, 10, "RetinaScan", align="L")

    pdf.set_xy(MARGIN, 20.5)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(*MUTED)
    pdf.cell(CONTENT_W, 5, "Retinal screening report", align="R")

    pdf.set_draw_color(*ACCENT)
    pdf.set_line_width(0.7)
    pdf.line(MARGIN, 28.5, PAGE_W - MARGIN, 28.5)

    # Meta row: analysis date/time and image file name.
    col_w = (CONTENT_W - GAP) / 2.0
    meta = [
        (MARGIN, "ANALYZED", result.get("time", "")),
        (MARGIN + col_w + GAP, "IMAGE FILE", result.get("name", "")),
    ]
    for x, label, value in meta:
        pdf.set_xy(x, 33)
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(*MUTED)
        pdf.cell(col_w, 4, label, align="L")
        pdf.set_xy(x, 37.5)
        pdf.set_font("Helvetica", "", 10.5)
        pdf.set_text_color(*INK)
        pdf.cell(col_w, 5, _safe(value), align="L")
    return 47.0


def _draw_images(pdf, y, result, opacity):
    """Original image and Grad-CAM overlay side by side. Returns next y."""
    img_rgb = result["image"]
    heatmap = result.get("heatmap")

    y_label = _section(pdf, y, "Image and heatmap")
    img_y = y_label + 0.5

    x_left = MARGIN
    x_right = MARGIN + CELL_W + GAP

    w_orig, h_orig = _fit(img_rgb, CELL_W, IMG_MAX_H)
    _draw_image(pdf, img_rgb, x_left + (CELL_W - w_orig) / 2.0, img_y, w_orig, h_orig)

    if heatmap is not None:
        try:
            overlay = overlay_gradcam(img_rgb, heatmap, alpha=opacity / 100.0)
            w_heat, h_heat = _fit(overlay, CELL_W, IMG_MAX_H)
            _draw_image(
                pdf, overlay, x_right + (CELL_W - w_heat) / 2.0, img_y, w_heat, h_heat
            )
        except Exception:  # noqa: BLE001 - report is still built without the overlay
            heatmap = None

    if heatmap is None:
        _draw_placeholder(
            pdf, x_right, img_y, CELL_W, h_orig, "Heatmap unavailable"
        )

    cap_y = img_y + h_orig + 2.0
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(*BODY)
    for x, caption in ((x_left, "Original image"), (x_right, "Grad-CAM heatmap")):
        pdf.set_xy(x, cap_y)
        pdf.cell(CELL_W, 5, caption, align="C")
    return cap_y + 5.0 + 6.0


def _draw_prediction(pdf, y, result):
    """Stage badge and confidence. Returns next y."""
    stage = result["stage"]
    confidence = float(result["confidence"])
    style = ui.stage_style(stage)
    bg = _hex_rgb(style["bg"], (243, 244, 246))
    fg = _hex_rgb(style["fg"], INK)

    y = _section(pdf, y, "Prediction result")

    # Rounded stage badge.
    badge_h = 9.0
    pdf.set_font("Helvetica", "B", 12)
    badge_w = pdf.get_string_width(_safe(stage)) + 10.0
    pdf.set_fill_color(*bg)
    pdf.rect(
        MARGIN, y, badge_w, badge_h, style="F", round_corners=True,
        corner_radius=badge_h / 2.0,
    )
    pdf.set_xy(MARGIN, y)
    pdf.set_text_color(*fg)
    pdf.cell(badge_w, badge_h, _safe(stage), align="C")

    # Confidence: big value, then the word "confidence".
    x = MARGIN + badge_w + 9.0
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*INK)
    value = "%.1f%%" % (confidence * 100.0)
    pdf.set_xy(x, y - 0.5)
    pdf.cell(28, badge_h + 0.5, value, align="L")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(*MUTED)
    pdf.set_xy(x + 28.0, y + 1.5)
    pdf.cell(30, 5, "confidence", align="L")

    return y + badge_h + 6.0


def _draw_probabilities(pdf, y, result):
    """Five labelled bars, one per class. Returns next y."""
    probs = result["probs"]
    stage = result["stage"]

    y = _section(pdf, y, "Class probabilities")

    row_h = 7.5
    bar_h = 2.6
    label_w = 32.0
    bar_x = MARGIN + 34.0
    val_w = 15.0
    bar_w = CONTENT_W - 34.0 - val_w - 3.0
    val_x = PAGE_W - MARGIN - val_w
    radius = bar_h / 2.0

    for i, name in enumerate(utils.CLASS_NAMES):
        prob = float(probs[i]) if i < len(probs) else 0.0
        percent = prob * 100.0
        predicted = name == stage
        dot = _hex_rgb(ui.stage_style(name)["dot"], MUTED)
        cy = y + i * row_h

        pdf.set_xy(MARGIN, cy)
        pdf.set_font("Helvetica", "B" if predicted else "", 10)
        pdf.set_text_color(*(INK if predicted else BODY))
        pdf.cell(label_w, row_h, _safe(name), align="L")

        pdf.set_fill_color(*TRACK)
        pdf.rect(
            bar_x, cy + (row_h - bar_h) / 2.0, bar_w, bar_h, style="F",
            round_corners=True, corner_radius=radius,
        )
        if percent >= 0.05:
            fill_w = min(max(bar_w * percent / 100.0, bar_h), bar_w)
            pdf.set_fill_color(*dot)
            pdf.rect(
                bar_x, cy + (row_h - bar_h) / 2.0, fill_w, bar_h, style="F",
                round_corners=True, corner_radius=radius,
            )

        pdf.set_xy(val_x, cy)
        pdf.set_font("Helvetica", "B" if predicted else "", 10)
        pdf.set_text_color(*(INK if predicted else BODY))
        pdf.cell(val_w, row_h, "%.1f%%" % percent, align="R")

    return y + len(utils.CLASS_NAMES) * row_h + 5.0


def _draw_guidance(pdf, y, result):
    """Advice text and the two meta rows. Returns next y."""
    advice = utils.get_advice(result["stage"])
    y = _section(pdf, y, "Guidance")

    line_h = 5.0
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*INK)
    lines = pdf.multi_cell(
        CONTENT_W, line_h, _safe(advice["advice"]), dry_run=True, output="LINES"
    )
    for line in lines:
        pdf.set_xy(MARGIN, y)
        pdf.cell(CONTENT_W, line_h, line, align="L")
        y += line_h
    y += 2.0

    rows = [
        ("Suggested timing", advice["timing"]),
        ("Who to see", advice["specialist"]),
    ]
    for label, value in rows:
        pdf.set_draw_color(*LINE)
        pdf.set_line_width(0.3)
        pdf.line(MARGIN, y, PAGE_W - MARGIN, y)
        y += 1.2
        pdf.set_xy(MARGIN, y)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(*MUTED)
        pdf.cell(CONTENT_W / 2.0, 5.5, _safe(label), align="L")
        pdf.set_xy(MARGIN, y)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(*INK)
        pdf.cell(CONTENT_W, 5.5, _safe(value), align="R")
        y += 5.5
    return y + 4.0


def _draw_disclaimer(pdf, y):
    """Disclaimer line at the bottom of the page."""
    if y > BOTTOM - 9.0:
        pdf.add_page()
        y = MARGIN
    pdf.set_draw_color(*LINE)
    pdf.set_line_width(0.3)
    pdf.line(MARGIN, y, PAGE_W - MARGIN, y)
    pdf.set_xy(MARGIN, y + 2.5)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(*MUTED)
    pdf.cell(CONTENT_W, 5, ui.DISCLAIMER, align="C")


def build_report(result, opacity=55):
    """Build the PDF report for one analysis result.

    result: the st.session_state["result"] dictionary.
    opacity: current heatmap opacity in percent (0..100).
    Returns (pdf_bytes, file_name).
    """
    opacity = min(max(int(opacity), 0), 100)

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(False)
    pdf.set_margins(MARGIN, MARGIN, MARGIN)
    pdf.set_title("RetinaScan Report")
    pdf.set_creator("RetinaScan")
    pdf.add_page()

    y = _draw_header(pdf, result)
    y = _draw_images(pdf, y, result, opacity)
    y = _draw_prediction(pdf, y, result)
    y = _draw_probabilities(pdf, y, result)
    y = _draw_guidance(pdf, y, result)
    _draw_disclaimer(pdf, max(y, PAGE_H - MARGIN - 11.0))

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    return BytesIO(pdf.output()).getvalue(), "RetinaScan_Report_%s.pdf" % stamp
