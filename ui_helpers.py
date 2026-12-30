"""Shared UI helpers for RetinaScan.

- Brand colours and style rules (light theme, white background, teal accent).
- Left navigation rail (thin icon rail, opens to show labels).
- Cached model loader and friendly error messages.
- Thumbnail helper for the History table.
"""

import base64
from io import BytesIO
from urllib.parse import quote

from PIL import Image
from tensorflow import keras
import streamlit as st

import utils

DISCLAIMER = "Screening aid only. Not a medical diagnosis."

ACCENT = "#0E7C86"

# Colour for each stage: text colour, light background, solid dot/bar colour.
STAGE_STYLES = {
    "No DR": {"fg": "#166534", "bg": "#DCFCE7", "dot": "#16A34A"},
    "Mild": {"fg": "#92400E", "bg": "#FEF3C7", "dot": "#D97706"},
    "Moderate": {"fg": "#9A3412", "bg": "#FFEDD5", "dot": "#EA580C"},
    "Severe": {"fg": "#991B1B", "bg": "#FEE2E2", "dot": "#DC2626"},
    "Proliferative DR": {"fg": "#7F1D1D", "bg": "#FECACA", "dot": "#B91C1C"},
}
_FALLBACK_STYLE = {"fg": "#374151", "bg": "#F3F4F6", "dot": "#6B7280"}

# Navigation items: (page name, widget key, icon name).
NAV_ITEMS = [
    ("Analyze", "nav_analyze", "analyze"),
    ("History", "nav_history", "history"),
    ("About", "nav_about", "about"),
]

# Simple line icons (24x24). Used as CSS masks, so the colour comes from the text.
ICONS = {
    "menu": (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
        "stroke='black' stroke-width='2' stroke-linecap='round'>"
        "<path d='M4 6h16M4 12h16M4 18h16'/></svg>"
    ),
    "close": (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
        "stroke='black' stroke-width='2' stroke-linecap='round'>"
        "<path d='M6 6l12 12M18 6L6 18'/></svg>"
    ),
    "analyze": (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
        "stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<path d='M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2"
        "M7 21H5a2 2 0 0 1-2-2v-2'/><circle cx='12' cy='12' r='3'/></svg>"
    ),
    "history": (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
        "stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<circle cx='12' cy='12' r='9'/><path d='M12 7v5l3 2'/></svg>"
    ),
    "about": (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
        "stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<circle cx='12' cy='12' r='9'/><path d='M12 11v5M12 8h.01'/></svg>"
    ),
}

BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp, .stApp * {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
/* Keep Streamlit's built-in icon font working. */
.stApp [data-testid="stIconMaterial"],
.stApp [data-testid="stIconMaterial"] * {
    font-family: 'Material Symbols Rounded' !important;
    font-feature-settings: 'liga' !important;
}
.stApp { background: #FFFFFF; color: #111827; }

header[data-testid="stHeader"],
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display: none !important; }

[data-testid="stMain"] {
    margin-left: var(--rail-w);
    width: calc(100% - var(--rail-w));
    transition: margin-left .18s ease;
}
.block-container {
    padding: 1.8rem 2.4rem 4.5rem 2.4rem;
    max-width: 1220px;
}

/* ---------- Left navigation rail ---------- */
.st-key-rail {
    position: fixed;
    top: 0;
    left: 0;
    bottom: 0;
    height: 100vh;
    width: var(--rail-w);
    box-sizing: border-box;
    padding: 14px 10px;
    gap: 0.3rem;
    background: #FFFFFF;
    border-right: 1px solid #E6E8EC;
    z-index: 1000000;
    overflow: hidden;
    transition: width .18s ease;
}
.st-key-rail .stButton button {
    width: 100%;
    height: 44px;
    min-height: 44px;
    padding: 0 12px;
    border: none;
    border-radius: 10px;
    background: transparent;
    color: #4B5563;
    box-shadow: none;
    display: flex;
    align-items: center;
    justify-content: flex-start;
    gap: 12px;
}
.st-key-rail .stButton button:hover {
    background: #F3F4F6;
    color: #111827;
    border: none;
}
.st-key-rail .stButton button p {
    font-size: 0.92rem;
    font-weight: 500;
    margin: 0;
    white-space: nowrap;
}
.st-key-rail .stButton button::before {
    content: "";
    flex: 0 0 20px;
    width: 20px;
    height: 20px;
    background-color: currentColor;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-size: contain;
    mask-size: contain;
}
.st-key-rail .stButton button[data-testid="stBaseButton-primary"],
.st-key-rail .stButton button[kind="primary"] {
    background: rgba(14, 124, 134, 0.10) !important;
    color: #0B6B73 !important;
    border: none !important;
}
.st-key-rail .stButton button[data-testid="stBaseButton-primary"] p,
.st-key-rail .stButton button[kind="primary"] p { font-weight: 600; }
.st-key-rail .stButton button[data-testid="stBaseButton-primary"]:hover,
.st-key-rail .stButton button[kind="primary"]:hover {
    background: rgba(14, 124, 134, 0.16) !important;
    color: #0B6B73 !important;
}
.rs-brand {
    font-size: 1.08rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #0E7C86;
    padding: 6px 10px 10px;
    white-space: nowrap;
}

/* ---------- Shared text ---------- */
.rs-h1 {
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #111827;
    line-height: 1.2;
}
.rs-sub { font-size: 0.9rem; color: #6B7280; margin-top: 4px; }
.rs-page-head { margin-bottom: 1.2rem; }
.rs-label {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #6B7280;
    margin-bottom: 10px;
}

/* ---------- Upload card (empty state) ---------- */
.st-key-upload_card {
    max-width: 620px;
    margin: 9vh auto 0;
    padding: 44px 40px 36px;
    background: #FFFFFF;
    border: 1px solid #E6E8EC;
    border-radius: 18px;
    box-shadow: 0 14px 40px rgba(17, 24, 39, 0.08), 0 2px 6px rgba(17, 24, 39, 0.04);
    gap: 0.9rem;
}
.rs-upload-title {
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #111827;
    text-align: center;
}
.rs-upload-hint {
    font-size: 0.9rem;
    color: #6B7280;
    text-align: center;
    margin-top: 6px;
    margin-bottom: 6px;
}
.st-key-upload_card [data-testid="stFileUploaderDropzone"] {
    background: #FAFBFC;
    border: 1.5px dashed #CBD5E1;
    border-radius: 12px;
    padding: 18px;
    justify-content: center;
}
.st-key-upload_card [data-testid="stFileUploaderDropzone"]:hover {
    border-color: #0E7C86;
    background: #F4FAFA;
}
.st-key-upload_card [data-testid="stElementContainer"] { width: 100% !important; }
.st-key-upload_card .stButton { width: 100%; }
.st-key-upload_card .stButton button {
    width: 100%;
    height: 46px;
    font-weight: 600;
    border-radius: 10px;
}

/* ---------- Result dashboard ---------- */
.st-key-image_card {
    padding: 14px;
    background: #FFFFFF;
    border: 1px solid #E6E8EC;
    border-radius: 16px;
    box-shadow: 0 1px 3px rgba(17, 24, 39, 0.06);
    gap: 0.6rem;
}
.st-key-image_card img { border-radius: 10px; }
.st-key-card_stage,
.st-key-card_probs,
.st-key-card_guidance {
    padding: 18px 20px;
    background: #FFFFFF;
    border: 1px solid #E6E8EC;
    border-radius: 14px;
    box-shadow: 0 1px 3px rgba(17, 24, 39, 0.06);
    gap: 0.4rem;
}
.st-key-result_actions { gap: 0.5rem; }
.st-key-result_actions [data-testid="stElementContainer"] { width: 100% !important; }
.st-key-result_actions .stButton,
.st-key-result_actions .stDownloadButton { width: 100%; }
.st-key-result_actions .stButton button,
.st-key-result_actions .stDownloadButton button {
    width: 100%;
    height: 44px;
    font-weight: 600;
    border-radius: 10px;
}

.rs-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 1rem;
}
.rs-badge-sm { font-size: 0.86rem; padding: 4px 12px; }
.rs-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.rs-stage-row { margin-bottom: 14px; }
.rs-conf { display: flex; align-items: baseline; gap: 8px; }
.rs-conf-value {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #111827;
    line-height: 1;
}
.rs-conf-cap { font-size: 0.9rem; color: #6B7280; }

.rs-bars { display: flex; flex-direction: column; gap: 10px; }
.rs-bar-row {
    display: grid;
    grid-template-columns: 128px 1fr 54px;
    align-items: center;
    gap: 10px;
}
.rs-bar-label { font-size: 0.86rem; color: #4B5563; }
.rs-bar-val {
    font-size: 0.86rem;
    color: #4B5563;
    text-align: right;
    font-variant-numeric: tabular-nums;
}
.rs-pred .rs-bar-label, .rs-pred .rs-bar-val { color: #111827; font-weight: 600; }
.rs-bar-track { height: 8px; background: #F1F3F5; border-radius: 999px; overflow: hidden; }
.rs-bar-fill { height: 100%; border-radius: 999px; min-width: 2px; }

.rs-g-text { font-size: 0.95rem; color: #111827; line-height: 1.5; margin-bottom: 12px; }
.rs-g-meta {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    font-size: 0.88rem;
    padding: 7px 0;
    border-top: 1px solid #F0F2F4;
}
.rs-g-meta span { color: #6B7280; }
.rs-g-meta b { color: #111827; font-weight: 600; text-align: right; }
.rs-g-disclaimer {
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid #F0F2F4;
    font-size: 0.84rem;
    color: #6B7280;
}

/* ---------- History table ---------- */
.rs-table-card {
    background: #FFFFFF;
    border: 1px solid #E6E8EC;
    border-radius: 14px;
    box-shadow: 0 1px 3px rgba(17, 24, 39, 0.06);
    overflow: hidden;
    margin-top: 1rem;
}
.rs-table { width: 100%; border-collapse: collapse; }
.rs-table th {
    text-align: left;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #6B7280;
    padding: 14px 20px;
    background: #FAFBFC;
    border-bottom: 1px solid #E6E8EC;
}
.rs-table td {
    padding: 12px 20px;
    border-bottom: 1px solid #F0F2F4;
    vertical-align: middle;
    font-size: 0.92rem;
    color: #111827;
}
.rs-table tr:last-child td { border-bottom: none; }
.rs-thumb {
    width: 52px;
    height: 52px;
    object-fit: cover;
    border-radius: 8px;
    border: 1px solid #E6E8EC;
    display: block;
    background: #000000;
}
.rs-num { font-weight: 600; font-variant-numeric: tabular-nums; }
.rs-time { color: #6B7280; }

.st-key-history_empty {
    max-width: 560px;
    margin: 10vh auto 0;
    padding: 40px 36px;
    text-align: center;
    background: #FFFFFF;
    border: 1px solid #E6E8EC;
    border-radius: 16px;
    box-shadow: 0 10px 30px rgba(17, 24, 39, 0.06);
    gap: 0.5rem;
}
.rs-empty-title { font-size: 1.15rem; font-weight: 700; color: #111827; }
.rs-empty-text { font-size: 0.92rem; color: #6B7280; margin: 6px 0 10px; }
.st-key-history_empty .stButton { display: flex; justify-content: center; }

/* ---------- About note ---------- */
.rs-note {
    margin-top: 1.4rem;
    padding: 14px 18px;
    background: #F4FAFA;
    border: 1px solid #CDE7E9;
    border-radius: 12px;
    font-size: 0.9rem;
    color: #0B6B73;
    font-weight: 500;
}
"""

NAV_CLOSED_CSS = """
.st-key-rail .stButton button { justify-content: center; padding: 0; }
.st-key-rail .stButton button p { display: none; }
.st-key-rail .rs-brand { display: none; }
"""


def stage_style(stage):
    """Return colours {fg, bg, dot} for a stage name."""
    return STAGE_STYLES.get(stage, _FALLBACK_STYLE)


def _mask_uri(svg):
    """Turn an SVG string into a CSS url() for mask-image."""
    return 'url("data:image/svg+xml,%s")' % quote(svg, safe="")


def inject_css(rail_open):
    """Add the global CSS for the current rail state."""
    rail_width = 232 if rail_open else 64
    icon_rules = []
    for _name, key, icon in NAV_ITEMS:
        uri = _mask_uri(ICONS[icon])
        icon_rules.append(
            ".st-key-%s button::before { -webkit-mask-image: %s; mask-image: %s; }"
            % (key, uri, uri)
        )
    toggle_uri = _mask_uri(ICONS["close" if rail_open else "menu"])
    icon_rules.append(
        ".st-key-nav_toggle button::before { -webkit-mask-image: %s; mask-image: %s; }"
        % (toggle_uri, toggle_uri)
    )
    css = (
        "<style>\n"
        ":root { --rail-w: %dpx; }\n" % rail_width
        + BASE_CSS
        + ("" if rail_open else NAV_CLOSED_CSS)
        + "\n".join(icon_rules)
        + "\n</style>"
    )
    st.markdown(css, unsafe_allow_html=True)


def _goto(page):
    st.session_state["page"] = page


def _toggle_rail():
    st.session_state["rail_open"] = not st.session_state.get("rail_open", False)


def current_page():
    """Return the page chosen in the navigation rail."""
    page = st.session_state.get("page", "Analyze")
    if page not in [name for name, _key, _icon in NAV_ITEMS]:
        return "Analyze"
    return page


def render_rail():
    """Draw the fixed left rail: hamburger, brand and the 3 page buttons."""
    page = current_page()
    rail_open = st.session_state.get("rail_open", False)

    with st.container(key="rail"):
        st.button(
            "Menu",
            key="nav_toggle",
            type="tertiary",
            on_click=_toggle_rail,
            help=None if rail_open else "Open menu",
        )
        st.markdown('<div class="rs-brand">RetinaScan</div>', unsafe_allow_html=True)
        for name, key, _icon in NAV_ITEMS:
            st.button(
                name,
                key=key,
                type="primary" if name == page else "tertiary",
                on_click=_goto,
                args=(name,),
                help=None if rail_open else name,
            )


@st.cache_resource(show_spinner=False)
def load_model_cached(path_str):
    """Load the Keras model once and keep it in memory."""
    return keras.models.load_model(path_str)


def get_model():
    """Return (model, error_message). model is None when loading fails."""
    path = utils.MODEL_PATH
    if not path.exists():
        return (
            None,
            "Model file not found at `%s`. Place the trained model "
            "(`dr_model_improved.keras`) in the `models` folder and reload the page."
            % path,
        )
    try:
        return load_model_cached(str(path)), None
    except Exception as exc:  # noqa: BLE001 - show a friendly message
        return (
            None,
            "The model file could not be loaded. It may be damaged or saved with "
            "a different Keras version. Details: %s" % exc,
        )


def thumb_data_uri(img_rgb, size=128):
    """Make a small JPEG data URI from an RGB image (for the History table)."""
    height, width = img_rgb.shape[:2]
    scale = size / float(max(height, width))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    pil = Image.fromarray(img_rgb).resize((new_w, new_h), Image.LANCZOS)
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=72)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
