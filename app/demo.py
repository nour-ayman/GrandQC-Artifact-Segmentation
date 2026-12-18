import base64
import html
import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

# Benzawed el root folder fe sys.path aashan ne2dar ne3mel import men src.evaluate
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluate import (
    ARTIFACT_CLASS_IDS,
    DEFAULT_CLASS_COLORS,
    DEFAULT_CLASS_NAMES,
    load_model_from_checkpoint,
    mask_to_color,
    predict_mask,
)


# E3dadat el page
st.set_page_config(
    page_title="GrandQC — Pathology Artifact Segmentation",
    page_icon="🔬",
    layout="wide",
)


# =====================================================================
# Pixel-Art / Retro Lab Theme (CSS bas — mafeesh packages gdeeda)
# =====================================================================
PIXEL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap');

:root {
  --pq-bg: #141024;
  --pq-panel: #1f1938;
  --pq-panel-2: #2a2250;
  --pq-line: #3b3170;
  --pq-shadow: #0b0816;
  --pq-ink: #ece9ff;
  --pq-muted: #9a94c7;
  --pq-pass: #3ef0a8;
  --pq-reject: #ff4d6d;
  --pq-amber: #ffb703;
  --pq-cyan: #4cc9f0;
  --pq-head: 'Press Start 2P', monospace;
  --pq-body: 'VT323', monospace;
}

/* ---------- App shell ---------- */
.stApp {
  background-color: var(--pq-bg);
  background-image:
    linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px);
  background-size: 16px 16px;
  color: var(--pq-ink);
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1400px; }

.stApp, .stApp p, .stApp li, .stApp label,
.stMarkdown, [data-testid="stWidgetLabel"] p,
[data-baseweb="select"] div,
[data-testid="stFileUploaderDropzoneInstructions"] span:not([data-testid="stIconMaterial"]),
[data-testid="stFileUploaderDropzone"] small {
  font-family: var(--pq-body) !important;
  font-size: 1.2rem;
  letter-spacing: 0.02em;
}
.stApp h1, .stApp h2, .stApp h3 {
  font-family: var(--pq-head) !important;
  color: var(--pq-ink);
  letter-spacing: 0.04em;
  line-height: 1.6;
}
/* Ne7afez 3ala el Material icons beta3et Streamlit (specificity a3la men ay font override) */
.stApp [data-testid="stIconMaterial"],
[data-testid="stSidebar"] [data-testid="stIconMaterial"],
.stApp .material-symbols-rounded {
  font-family: 'Material Symbols Rounded' !important;
}
/* Ne5abbi el icon gowa zorar el upload aashan yeb2a text pixel bas */
[data-testid="stFileUploaderDropzone"] button [data-testid="stIconMaterial"] {
  display: none !important;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background: var(--pq-panel);
  border-right: 3px solid var(--pq-shadow);
  box-shadow: 4px 0 0 var(--pq-line);
}
[data-testid="stSidebar"] h1 {
  font-size: 0.85rem !important;
  color: var(--pq-amber);
  text-transform: uppercase;
  padding-bottom: 0.6rem;
  border-bottom: 3px dashed var(--pq-line);
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  color: var(--pq-cyan);
  text-transform: uppercase;
  font-size: 1.15rem;
}

/* ---------- Selectbox ---------- */
[data-baseweb="select"] > div {
  background: var(--pq-panel-2) !important;
  border: 3px solid var(--pq-line) !important;
  border-radius: 0 !important;
  box-shadow: 3px 3px 0 var(--pq-shadow);
  color: var(--pq-ink) !important;
  transition: border-color .15s ease, transform .15s ease;
}
[data-baseweb="select"] > div:hover { border-color: var(--pq-amber) !important; }
[data-baseweb="popover"] ul, [data-baseweb="menu"] {
  background: var(--pq-panel-2) !important;
  border: 3px solid var(--pq-amber) !important;
  border-radius: 0 !important;
}
[data-baseweb="popover"] li { font-family: var(--pq-body) !important; font-size: 1.2rem; }

/* ---------- Sliders ---------- */
[data-testid="stSlider"] [role="slider"] {
  border-radius: 0 !important;
  width: 16px !important;
  height: 16px !important;
  background: var(--pq-amber) !important;
  border: 3px solid var(--pq-shadow) !important;
  box-shadow: 2px 2px 0 var(--pq-shadow) !important;
  transition: transform .15s ease;
}
[data-testid="stSlider"] [role="slider"]:hover { transform: translate(-1px, -1px); }
[data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSliderThumbValue"] {
  font-family: var(--pq-head) !important;
  font-size: 0.55rem !important;
  color: var(--pq-amber) !important;
}
[data-testid="stSlider"] div[data-baseweb="slider"] > div > div {
  border-radius: 0 !important;
}

/* ---------- File uploader ---------- */
[data-testid="stFileUploader"] [data-testid="stWidgetLabel"] p {
  font-family: var(--pq-head) !important;
  font-size: 0.65rem !important;
  color: var(--pq-amber);
  text-transform: uppercase;
}
[data-testid="stFileUploaderDropzone"] {
  background: var(--pq-panel) !important;
  border: 3px dashed var(--pq-amber) !important;
  border-radius: 0 !important;
  box-shadow: 4px 4px 0 var(--pq-shadow);
  transition: transform .2s ease, box-shadow .2s ease, background .2s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  background: var(--pq-panel-2) !important;
  transform: translate(-2px, -2px);
  box-shadow: 6px 6px 0 var(--pq-shadow);
}
[data-testid="stFileUploaderFile"] {
  font-family: var(--pq-body) !important;
}

/* ---------- Buttons (download + uploader browse) ---------- */
.stButton > button,
.stDownloadButton > button,
[data-testid="stFileUploaderDropzone"] button {
  font-family: var(--pq-head) !important;
  font-size: 0.62rem !important;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--pq-bg) !important;
  background: var(--pq-pass) !important;
  border: 3px solid var(--pq-shadow) !important;
  border-radius: 0 !important;
  box-shadow: 4px 4px 0 var(--pq-shadow);
  padding: 0.75rem 1.1rem !important;
  transition: transform .15s ease, box-shadow .15s ease, background .15s ease;
}
.stButton > button p, .stDownloadButton > button p,
[data-testid="stFileUploaderDropzone"] button p {
  font-family: var(--pq-head) !important;
  font-size: 0.62rem !important;
}
.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stFileUploaderDropzone"] button:hover {
  transform: translate(-2px, -2px);
  box-shadow: 6px 6px 0 var(--pq-shadow);
  background: #6bf7bf !important;
}
.stButton > button:active,
.stDownloadButton > button:active,
[data-testid="stFileUploaderDropzone"] button:active {
  transform: translate(4px, 4px);
  box-shadow: 0 0 0 var(--pq-shadow);
}
[data-testid="stFileUploaderDropzone"] button { background: var(--pq-amber) !important; }

/* ---------- Animations ---------- */
@keyframes pqRise {
  from { opacity: 0; transform: translateY(14px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes pqPulse {
  0%   { box-shadow: 0 0 0 0 var(--pq-dot); }
  70%  { box-shadow: 0 0 0 6px transparent; }
  100% { box-shadow: 0 0 0 0 transparent; }
}
@keyframes pqFill {
  from { transform: scaleX(0); }
  to   { transform: scaleX(1); }
}
.pq-reveal { animation: pqRise .35s cubic-bezier(.2,.8,.2,1) both; }

/* ---------- Generic pixel panel ---------- */
.pq-panel {
  background: var(--pq-panel);
  border: 3px solid var(--pq-line);
  box-shadow: 4px 4px 0 var(--pq-shadow);
  image-rendering: pixelated;
  transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}
.pq-panel:hover {
  transform: translate(-2px, -2px);
  box-shadow: 6px 6px 0 var(--pq-shadow);
  border-color: var(--pq-cyan);
}

/* ---------- Hero ---------- */
.pq-hero { padding: 1.2rem 1.4rem; margin-bottom: 1.4rem; border-color: var(--pq-amber); }
.pq-hero:hover { border-color: var(--pq-amber); }
.pq-hero-tag {
  display: inline-block;
  font-family: var(--pq-head);
  font-size: 0.55rem;
  color: var(--pq-bg);
  background: var(--pq-amber);
  padding: 0.35rem 0.5rem;
  margin-bottom: 0.8rem;
  box-shadow: 2px 2px 0 var(--pq-shadow);
}
.pq-hero h1 {
  font-size: clamp(0.95rem, 2vw, 1.45rem) !important;
  margin: 0 0 0.6rem 0 !important;
  padding: 0 !important;
  color: var(--pq-ink);
  text-shadow: 3px 3px 0 var(--pq-shadow);
}
.pq-hero p { color: var(--pq-muted); margin: 0; font-size: 1.3rem; }

/* ---------- Section titles ---------- */
.pq-section {
  display: flex; align-items: center; gap: 0.6rem;
  font-family: var(--pq-head);
  font-size: 0.72rem;
  color: var(--pq-cyan);
  text-transform: uppercase;
  margin: 1.6rem 0 0.8rem 0;
}
.pq-section::before {
  content: ""; width: 10px; height: 10px;
  background: var(--pq-cyan);
  box-shadow: 2px 2px 0 var(--pq-shadow);
}
.pq-section::after {
  content: ""; flex: 1; height: 3px;
  background: repeating-linear-gradient(90deg, var(--pq-line) 0 6px, transparent 6px 10px);
}

/* ---------- Status dots & chips ---------- */
.pq-dot {
  --pq-dot: var(--pq-pass);
  display: inline-block;
  width: 10px; height: 10px;
  background: var(--pq-dot);
  animation: pqPulse 1.6s ease-out infinite;
}
.pq-dot.amber  { --pq-dot: var(--pq-amber); }
.pq-dot.reject { --pq-dot: var(--pq-reject); }
.pq-chip {
  display: flex; align-items: center; gap: 0.55rem;
  padding: 0.55rem 0.7rem;
  background: var(--pq-bg);
  border: 3px solid var(--pq-amber);
  box-shadow: 3px 3px 0 var(--pq-shadow);
  font-family: var(--pq-head);
  font-size: 0.5rem;
  color: var(--pq-amber);
  text-transform: uppercase;
  line-height: 1.6;
}
.pq-chip-note {
  margin-top: 0.5rem;
  color: var(--pq-muted);
  font-family: var(--pq-body);
  font-size: 1.05rem;
  line-height: 1.15;
}
.pq-divider {
  height: 3px; margin: 1.2rem 0;
  background: repeating-linear-gradient(90deg, var(--pq-line) 0 6px, transparent 6px 10px);
}

/* ---------- Empty state ---------- */
.pq-empty {
  text-align: center;
  padding: 2.2rem 1rem;
  border-style: dashed;
}
.pq-empty .pq-empty-title {
  font-family: var(--pq-head);
  font-size: 0.75rem;
  color: var(--pq-amber);
  margin-bottom: 0.7rem;
}
.pq-empty p { color: var(--pq-muted); margin: 0; }

/* ---------- QC verdict panel ---------- */
.pq-verdict {
  --pq-accent: var(--pq-pass);
  position: relative;
  padding: 1.1rem 1.3rem 1.3rem;
  background:
    repeating-linear-gradient(0deg, rgba(255,255,255,0.03) 0 2px, transparent 2px 4px),
    var(--pq-panel);
  border: 3px solid var(--pq-accent);
  box-shadow: 5px 5px 0 var(--pq-shadow), inset 0 0 0 3px var(--pq-shadow);
}
.pq-verdict.reject { --pq-accent: var(--pq-reject); }
.pq-verdict-head {
  display: flex; align-items: center; justify-content: space-between; gap: 1rem;
  font-family: var(--pq-head);
  font-size: 0.55rem;
  color: var(--pq-muted);
  text-transform: uppercase;
  margin-bottom: 0.9rem;
}
.pq-verdict-head .left { display: flex; align-items: center; gap: 0.6rem; }
.pq-verdict-body { display: flex; align-items: center; gap: 1.2rem; flex-wrap: wrap; }
.pq-badge {
  font-family: var(--pq-head);
  font-size: clamp(0.75rem, 1.6vw, 1.05rem);
  color: var(--pq-bg);
  background: var(--pq-accent);
  padding: 0.75rem 0.9rem;
  border: 3px solid var(--pq-shadow);
  box-shadow: 4px 4px 0 var(--pq-shadow);
  text-transform: uppercase;
  line-height: 1.5;
}
.pq-verdict-text { font-size: 1.35rem; color: var(--pq-ink); flex: 1; min-width: 240px; }
.pq-verdict-text b { color: var(--pq-accent); }
.pq-gauge { margin-top: 1rem; }
.pq-gauge-track {
  position: relative; height: 18px;
  background: var(--pq-bg);
  border: 3px solid var(--pq-shadow);
}
.pq-gauge-fill {
  height: 100%;
  background: repeating-linear-gradient(90deg, var(--pq-accent) 0 8px, transparent 8px 10px);
  transform-origin: left center;
  animation: pqFill .4s steps(10) both;
}
.pq-gauge-marker {
  position: absolute; top: -7px; bottom: -7px; width: 4px;
  background: var(--pq-amber);
  box-shadow: 2px 0 0 var(--pq-shadow);
}
.pq-gauge-legend {
  display: flex; justify-content: space-between;
  color: var(--pq-muted); font-size: 1.05rem; margin-top: 0.35rem;
}

/* ---------- Metric cards ---------- */
.pq-metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 1rem;
  margin-top: 1.2rem;
}
.pq-metric { padding: 0.8rem 0.9rem; }
.pq-metric-label {
  font-family: var(--pq-head); font-size: 0.5rem;
  color: var(--pq-muted); text-transform: uppercase; margin-bottom: 0.5rem;
}
.pq-metric-value { font-size: 2rem; line-height: 1; color: var(--pq-ink); }
.pq-metric-value.amber { color: var(--pq-amber); }
.pq-metric-value.cyan  { color: var(--pq-cyan); }

/* ---------- Image frames ---------- */
.pq-frame { padding: 0; overflow: hidden; }
.pq-frame-head {
  display: flex; justify-content: space-between; align-items: center;
  padding: 0.6rem 0.75rem;
  background: var(--pq-panel-2);
  border-bottom: 3px solid var(--pq-line);
  font-family: var(--pq-head); font-size: 0.58rem;
  color: var(--pq-ink); text-transform: uppercase;
}
.pq-frame-head .idx { color: var(--pq-amber); }
.pq-frame-body { padding: 0.6rem; background: var(--pq-bg); }
.pq-frame-body img {
  display: block; width: 100%; height: auto;
  border: 2px solid var(--pq-shadow);
  image-rendering: auto;              /* el pathology image tefdal sharp & natural */
}
.pq-frame-body img.pq-mask { image-rendering: pixelated; }  /* label map: crisp class edges */

/* ---------- Class stat cards ---------- */
.pq-stats {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 1rem;
}
.pq-stat { padding: 0.8rem 0.9rem; }
.pq-stat-head { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem; }
.pq-swatch {
  width: 14px; height: 14px; flex: none;
  border: 2px solid var(--pq-shadow);
  box-shadow: 2px 2px 0 var(--pq-shadow);
}
.pq-stat-name {
  font-family: var(--pq-head); font-size: 0.5rem;
  color: var(--pq-ink); text-transform: uppercase; line-height: 1.5;
}
.pq-stat-pct { font-size: 1.9rem; line-height: 1; margin-bottom: 0.5rem; }
.pq-bar {
  height: 12px;
  background: var(--pq-bg);
  border: 2px solid var(--pq-shadow);
}
.pq-bar-fill {
  height: 100%;
  transform-origin: left center;
  animation: pqFill .4s steps(8) both;
}

@media (prefers-reduced-motion: reduce) {
  .pq-reveal, .pq-gauge-fill, .pq-bar-fill, .pq-dot { animation: none !important; }
  .pq-panel, .stDownloadButton > button { transition: none !important; }
}
</style>
"""
st.markdown(PIXEL_CSS, unsafe_allow_html=True)


def generate_dummy_mask(image_np: np.ndarray, model_name: str) -> np.ndarray:
    """
    Dummy prediction mo2aqata le7ad ma yeb2a fe checkpoint 7a2i fe checkpoints/.
    El patch kollaha Normal Tissue (0), w fo2aha 3-5 blobs men el artifact classes bas (1..5).
    """
    h, w = image_np.shape[:2]
    seed_map = {"U-Net": 1, "DeepLabV3+": 2, "SegFormer": 3}
    rng = np.random.default_rng(seed_map.get(model_name, 0) + (h + w))

    # 0 = Normal Tissue (mesh artifact)
    mask = np.zeros((h, w), dtype=np.uint8)
    yy, xx = np.ogrid[:h, :w]

    num_artifacts = int(rng.integers(3, 6))
    for _ in range(num_artifacts):
        class_id = int(rng.choice(ARTIFACT_CLASS_IDS))
        cy = int(rng.integers(int(h * 0.1), int(h * 0.9)))
        cx = int(rng.integers(int(w * 0.1), int(w * 0.9)))
        ry = int(rng.integers(max(10, h // 12), max(15, h // 5)))
        rx = int(rng.integers(max(10, w // 12), max(15, w // 5)))

        ellipse = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
        mask[ellipse] = class_id

    return mask


def blend_overlay(image_np: np.ndarray, color_mask: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    """Bendmeg el color mask fo2 el sora. El artifacts bas betetlawen; Normal Tissue w Background shaffafeen."""
    overlay = image_np.astype(np.float32).copy()
    fg = np.isin(mask, ARTIFACT_CLASS_IDS)
    overlay[fg] = (1.0 - alpha) * overlay[fg] + alpha * color_mask[fg].astype(np.float32)
    return np.clip(overlay, 0, 255).astype(np.uint8)

def image_to_bytes(image_np: np.ndarray) -> bytes:
    """Benhawel el image array le PNG bytes aashan zorar el download."""
    buf = io.BytesIO()
    Image.fromarray(image_np).save(buf, format="PNG")
    return buf.getvalue()


# =====================================================================
# Rabt el model el 7a2i (law fe checkpoint mtdarrab fe checkpoints/)
# =====================================================================
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
MODEL_PREFIX = {"U-Net": "unet", "DeepLabV3+": "deeplab", "SegFormer": "segformer"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def find_checkpoint(model_name: str):
    """Bydawar 3ala {model}_{loss}_best.pth (el DRYRUN_* mesh bey-match). Law fe aktar men wa7ed bya5od el agdad."""
    prefix = MODEL_PREFIX.get(model_name)
    if prefix is None or not CHECKPOINT_DIR.exists():
        return None
    hits = list(CHECKPOINT_DIR.glob(f"{prefix}_*_best.pth"))
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


@st.cache_resource(show_spinner="Loading model weights...")
def get_model(ckpt_path: str):
    """Bey-load el model marra wa7da bas w Streamlit by-cache-o."""
    return load_model_from_checkpoint(ckpt_path, device=DEVICE)

# =====================================================================
# UI helpers (presentation bas — mabtghayyarsh ay logic)
# =====================================================================
def render_html(markup: str) -> None:
    """Bensheel el indentation wel newlines aashan el markdown parser mayhawelsh el HTML le code block."""
    compact = "".join(line.strip() for line in markup.splitlines())
    st.markdown(compact, unsafe_allow_html=True)


def to_hex(color) -> str:
    return "#{:02x}{:02x}{:02x}".format(int(color[0]), int(color[1]), int(color[2]))


def image_to_data_uri(image_np: np.ndarray) -> str:
    """Bensta5dem image_to_bytes nafsaha aashan ne3red el sora gowa pixel frame HTML."""
    return "data:image/png;base64," + base64.b64encode(image_to_bytes(image_np)).decode("ascii")


def section_title(text: str) -> None:
    render_html(f'<div class="pq-section">{html.escape(text)}</div>')


def image_frame(index: str, title: str, image_np: np.ndarray, delay: float, is_mask: bool = False) -> str:
    img_class = "pq-mask" if is_mask else ""
    return f"""
    <div class="pq-panel pq-frame pq-reveal" style="animation-delay:{delay:.2f}s;">
      <div class="pq-frame-head"><span>{html.escape(title)}</span><span class="idx">{index}</span></div>
      <div class="pq-frame-body">
        <img class="{img_class}" src="{image_to_data_uri(image_np)}" alt="{html.escape(title)}"/>
      </div>
    </div>
    """


# --- Sidebar Controls ---
st.sidebar.title("Controls")
selected_model = st.sidebar.selectbox(
    "Select Model",
    ["U-Net", "DeepLabV3+", "SegFormer"],
    index=2,
)
alpha = st.sidebar.slider("Overlay Opacity", min_value=0.1, max_value=0.9, value=0.5, step=0.05)
qc_threshold = st.sidebar.slider(
    "QC Reject Threshold (% Artifact)",
    min_value=1,
    max_value=50,
    value=10,
    step=1,
)

ckpt_path = find_checkpoint(selected_model)

with st.sidebar:
    if ckpt_path is not None:
        render_html(
            f"""
            <div class="pq-divider"></div>
            <div class="pq-chip" style="border-color:var(--pq-pass);color:var(--pq-pass);">
              <span class="pq-dot"></span><span>Live Model</span>
            </div>
            <div class="pq-chip-note">Weights: <code>{html.escape(ckpt_path.name)}</code> ({DEVICE})</div>
            """
        )
    else:
        render_html(
            f"""
            <div class="pq-divider"></div>
            <div class="pq-chip"><span class="pq-dot amber"></span><span>Dummy Mode</span></div>
            <div class="pq-chip-note">No trained <code>{MODEL_PREFIX[selected_model]}_*_best.pth</code> in
            <code>checkpoints/</code> yet — using dummy predictions.</div>
            """
        )

# --- Main Header ---
render_html(
    """
    <div class="pq-panel pq-hero pq-reveal">
      <div class="pq-hero-tag">▶ QC GATEKEEPER v0.1</div>
      <h1>Digital Pathology Artifact Segmentation (GrandQC)</h1>
      <p>QC gatekeeper prototype — upload a pathology patch to segment artifacts
      (tissue folds, air bubbles, ink marks, blur, foreign objects).</p>
    </div>
    """
)

# --- File Upload ---
uploaded_file = st.file_uploader(
    "Upload a pathology patch image",
    type=["png", "jpg", "jpeg", "tif", "tiff"],
)

if uploaded_file is None:
    render_html(
        """
        <div class="pq-panel pq-empty pq-reveal" style="margin-top:1rem;">
          <div class="pq-empty-title">INSERT SAMPLE ▮</div>
          <p>Upload a pathology patch image above to run the segmentation demo.</p>
        </div>
        """
    )
else:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    # Prediction: el model el 7a2i law fe checkpoint, w ella dummy
    mode_tag = "DUMMY"
    pred_mask = None
    if ckpt_path is not None:
        try:
            model, cfg = get_model(str(ckpt_path))
            with st.spinner("Running segmentation..."):
                pred_mask = predict_mask(model, image_np, image_size=cfg["data"]["image_size"], device=DEVICE)
            mode_tag = "LIVE"
        except Exception as e:  # checkpoint bayez aw mesh mtaba2 lel code: nerga3 lel dummy w nwarri el error
            st.error(f"Could not run {ckpt_path.name}: {e}. Falling back to dummy predictions.")
    if pred_mask is None:
        pred_mask = generate_dummy_mask(image_np, selected_model)

    color_mask = mask_to_color(pred_mask, DEFAULT_CLASS_COLORS)
    overlay_np = blend_overlay(image_np, color_mask, pred_mask, alpha)

    # El artifact % = el artifact classes bas (1..5); Normal Tissue w Background mesh artifacts
    total_pixels = pred_mask.size
    artifact_pixels = int(np.isin(pred_mask, ARTIFACT_CLASS_IDS).sum())
    artifact_pct = (artifact_pixels / total_pixels) * 100.0

    # --- QC Gatekeeper Verdict ---
    section_title("QC Gatekeeper Decision")
    is_reject = artifact_pct >= qc_threshold
    model_safe = html.escape(selected_model)

    if is_reject:
        verdict_cls, dot_cls, badge = "reject", "reject", "✖ FLAGGED / REJECT PATCH"
        verdict_text = (
            f"Detected <b>{artifact_pct:.1f}%</b> artifact area "
            f"(threshold: {qc_threshold}%). Model: <b>{model_safe}</b>."
        )
        status_word = "ALERT"
    else:
        verdict_cls, dot_cls, badge = "", "", "✔ PASS"
        verdict_text = (
            f"Only <b>{artifact_pct:.1f}%</b> artifact area detected "
            f"(threshold: {qc_threshold}%). Safe for downstream model. Model: <b>{model_safe}</b>."
        )
        status_word = "NOMINAL"

    gauge_width = min(max(artifact_pct, 0.0), 100.0)
    render_html(
        f"""
        <div class="pq-verdict {verdict_cls} pq-reveal">
          <div class="pq-verdict-head">
            <div class="left"><span class="pq-dot {dot_cls}"></span><span>Diagnostic // {status_word}</span></div>
                       <span>{model_safe} · {mode_tag}</span>
          </div>
          <div class="pq-verdict-body">
            <div class="pq-badge">{badge}</div>
            <div class="pq-verdict-text">{verdict_text}</div>
          </div>
          <div class="pq-gauge">
            <div class="pq-gauge-track">
              <div class="pq-gauge-fill" style="width:{gauge_width:.2f}%;"></div>
              <div class="pq-gauge-marker" style="left:calc({qc_threshold}% - 2px);" title="Threshold"></div>
            </div>
            <div class="pq-gauge-legend"><span>0%</span><span>▲ threshold {qc_threshold}%</span><span>100%</span></div>
          </div>
        </div>
        <div class="pq-metrics">
          <div class="pq-panel pq-metric pq-reveal" style="animation-delay:.05s;">
            <div class="pq-metric-label">Artifact Area</div>
            <div class="pq-metric-value" style="color:{'var(--pq-reject)' if is_reject else 'var(--pq-pass)'};">{artifact_pct:.1f}%</div>
          </div>
          <div class="pq-panel pq-metric pq-reveal" style="animation-delay:.10s;">
            <div class="pq-metric-label">Reject Threshold</div>
            <div class="pq-metric-value amber">{qc_threshold}%</div>
          </div>
          <div class="pq-panel pq-metric pq-reveal" style="animation-delay:.15s;">
            <div class="pq-metric-label">Artifact Pixels</div>
            <div class="pq-metric-value cyan">{artifact_pixels:,}</div>
          </div>
          <div class="pq-panel pq-metric pq-reveal" style="animation-delay:.20s;">
            <div class="pq-metric-label">Patch Size</div>
            <div class="pq-metric-value">{image_np.shape[1]}×{image_np.shape[0]}</div>
          </div>
        </div>
        """
    )

    # --- Side-by-Side Visualization ---
    section_title("Segmentation Viewer")
    col1, col2, col3 = st.columns(3)
    with col1:
        render_html(image_frame("01", "Original Patch", image_np, 0.10))
    with col2:
        render_html(image_frame("02", "Predicted Mask", color_mask, 0.18, is_mask=True))
    with col3:
        render_html(image_frame("03", "Overlay", overlay_np, 0.26))

    st.write("")
    # Download button lel overlay
    st.download_button(
        label="Download Overlay (PNG)",
        data=image_to_bytes(overlay_np),
        file_name=f"grandqc_{selected_model.lower()}_overlay.png",
        mime="image/png",
    )

    # --- Legend & Breakdown ---
    section_title("Class Legend & Area Breakdown")
    cards = []
    for i, (name, color) in enumerate(zip(DEFAULT_CLASS_NAMES, DEFAULT_CLASS_COLORS)):
        hex_color = to_hex(color)
        pct = (np.sum(pred_mask == i) / total_pixels) * 100.0
        bar_width = min(max(float(pct), 0.0), 100.0)
        cards.append(
            f"""
            <div class="pq-panel pq-stat pq-reveal" style="animation-delay:{0.05 * i:.2f}s;">
              <div class="pq-stat-head">
                <span class="pq-swatch" style="background:{hex_color};"></span>
                <span class="pq-stat-name">{html.escape(str(name))}</span>
              </div>
              <div class="pq-chip-note" style="margin:0 0 0.4rem 0;">{"artifact" if i in ARTIFACT_CLASS_IDS else "not counted in QC"}</div>
              <div class="pq-stat-pct" style="color:{hex_color};">{pct:.1f}%</div>
              <div class="pq-bar">
                <div class="pq-bar-fill" style="width:{bar_width:.2f}%;
                  background:repeating-linear-gradient(90deg,{hex_color} 0 6px,transparent 6px 8px);"></div>
              </div>
            </div>
            """
        )
    render_html(f'<div class="pq-stats">{"".join(cards)}</div>')