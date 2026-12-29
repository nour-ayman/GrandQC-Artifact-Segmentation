"""Wezzoscope (Member 5): el demo beta3 GrandQC.

    uv run streamlit run app/demo.py

ekhtar slide > el 3 models beyefhasooha > Dr. Wezza beye'ool PASS aw REJECT.
law el weights (*_best.pth) mawgooda fe checkpoints/ el models beteshtaghal live,
w law la' benesta3mel nafs el predictions met7afeza fe app/gallery/ (w maktoob SAVED badal LIVE).
"""
import base64
import html
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import (ARTIFACT_CLASS_IDS, DEFAULT_CLASS_COLORS, DEFAULT_CLASS_NAMES, load_model_from_checkpoint,
                          mask_to_color, predict_mask)

ASSETS, GALLERY, CHECKPOINTS = ROOT / "app" / "assets", ROOT / "app" / "gallery", ROOT / "checkpoints"
THRESHOLD = 10.0                                     # % artifact, nafs rakam notebooks/05_comparison.ipynb
OVERLAY = 0.5
MODELS = {"unet_ce": "U-Net", "deeplab_ce": "DeepLabV3+", "segformer_ce": "SegFormer"}
DECIDER = "segformer_ce"                             # a3la test mIoU, fa howa elly beyakhod el qarar
PLURAL = {1: "folds", 2: "dark spots", 3: "pen marks", 4: "air bubbles", 5: "blur"}
SHORT = {1: "Fold", 2: "Dark spot", 3: "Pen marking", 4: "Air bubble / edge", 5: "Out of focus"}
CLASSES_IN_DATA = (0, 1, 2, 4, 5)                    # Pen Marking w Background mesh mawgoodeen fe MPP20

st.set_page_config(page_title="Wezzoscope", page_icon="🔬", layout="wide", initial_sidebar_state="collapsed")


# --------------------------------------------------------------------------------------
# Shakl el page
# --------------------------------------------------------------------------------------
def b64(path):
    return base64.b64encode(path.read_bytes()).decode()


@st.cache_data
def css():
    sprites = "".join(f".wz-{n}{{background-image:url(data:image/png;base64,{b64(ASSETS / f'wezza_{n}.png')})}}"
                      for n in ("idle", "welcome", "pick", "scan", "ok", "reject"))
    fonts = "".join(f"@font-face{{font-family:'{name}';src:url(data:font/woff2;base64,{b64(ASSETS / file)}) format('woff2')}}"
                    for name, file in (("Press Start 2P", "press-start-2p.woff2"), ("VT323", "vt323.woff2")))
    return "<style>" + fonts + """
:root{--bg:#141024;--panel:#1f1938;--panel2:#2a2250;--line:#3b3170;--shade:#0b0816;--ink:#ece9ff;--muted:#aaa4d6;
      --ok:#3ec6a8;--bad:#ff5a67;--amber:#ffb703;--sky:#5bb8e8;--head:'Press Start 2P',monospace;--body:'VT323',monospace}
.stApp{background:var(--bg);background-image:linear-gradient(rgba(255,255,255,.025) 1px,transparent 1px),
      linear-gradient(90deg,rgba(255,255,255,.025) 1px,transparent 1px);background-size:16px 16px;color:var(--ink)}
header[data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none}
.block-container{padding-top:1.4rem;padding-bottom:3rem;max-width:1180px}
.stApp p,.stApp div,.stApp span{font-family:var(--body)}

.wz-top{display:flex;align-items:baseline;gap:18px;flex-wrap:wrap;border-bottom:3px solid var(--line);padding-bottom:14px}
.wz-logo{font-family:var(--head)!important;font-size:30px;color:var(--ink);text-shadow:4px 4px 0 var(--shade)}
.wz-logo b{color:var(--amber);font-weight:400}
.wz-tag{font-size:23px;color:var(--muted)}

.wz-stage{display:flex;align-items:stretch;gap:26px;margin:18px 0 14px}
.wz-window{position:relative;flex:none;background:linear-gradient(#bcdfe8 0 218px,#7fb3c4 218px 222px,#9cc9d6 222px);border:4px solid var(--edge,var(--sky));
      box-shadow:6px 6px 0 var(--shade);height:240px;width:256px;overflow:hidden}
.wz-sprite{width:256px;height:256px;margin:-22px 0 0 -4px;background-size:1024px 256px;image-rendering:pixelated;
      animation:wzplay 1s steps(4) infinite}
.wz-sprite.slow{animation-duration:1.5s}
@keyframes wzplay{to{background-position:-1024px 0}}
.wz-q::after{content:"?";position:absolute;left:44px;top:26px;font:34px var(--head);color:#d9480f;
      text-shadow:3px 3px 0 #fff;animation:wzbob 1s steps(2) infinite}
@keyframes wzbob{50%{transform:translateY(-8px)}}
.wz-say{position:relative;flex:1;background:var(--panel);border:4px solid var(--edge,var(--sky));box-shadow:6px 6px 0 var(--shade);
      padding:22px 28px;display:flex;flex-direction:column;justify-content:center}
.wz-say::before{content:"";position:absolute;left:-16px;top:92px;width:12px;height:20px;background:var(--edge,var(--sky));
      box-shadow:-8px 6px 0 -2px var(--edge,var(--sky))}
.wz-say h2,.wz-say h2 *{font-family:var(--head)!important}
.wz-say h2{font-size:24px!important;line-height:1.5;margin:0 0 8px;padding:0;color:var(--edge,var(--ink));font-weight:400}
.wz-say p{font-size:29px!important;line-height:1.15;margin:0;color:var(--ink)}

.wz-sec{font-family:var(--head)!important;font-size:13px;color:var(--sky);margin:22px 0 4px}
.wz-note{font-size:23px!important;color:var(--muted);margin:0 0 10px;line-height:1.15}
.wz-card{background:var(--panel);border:4px solid var(--edge,var(--line));box-shadow:5px 5px 0 var(--shade)}
.wz-card img{display:block;width:100%;height:auto}
.wz-cap{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:9px 11px;background:var(--panel2)}
.wz-cap span{font-family:var(--head)!important;font-size:11px;color:var(--ink)}
.wz-cap .v{color:var(--val,var(--muted))}
.wz-info{padding:9px 12px 11px;font-size:21px;line-height:1.2;color:var(--ink)}
.wz-info small{display:block;font-size:18px;color:var(--muted)}
.wz-legend{display:flex;flex-wrap:wrap;gap:8px 22px;margin:14px 0 4px;font-size:21px;color:var(--ink)}
.wz-legend i{display:inline-block;width:15px;height:15px;margin-right:8px;border:2px solid var(--shade);vertical-align:-2px}

/* lama ne2leb men safha le safha, el safha el adeema tekhtefy 3ala tool */
[data-stale="true"]{display:none}
.stButton>button{width:100%;border-radius:0;border:4px solid var(--shade);background:var(--amber);color:#1a1430;
      box-shadow:4px 4px 0 var(--shade);padding:9px 8px;transition:transform .1s}
.stButton>button p{font-family:var(--head)!important;font-size:11px;line-height:1.5}
.stButton>button:hover{background:#ffd15c;color:#1a1430;border-color:var(--shade);transform:translate(-2px,-2px)}
.stButton>button:active{transform:translate(3px,3px);box-shadow:0 0 0}
.stButton>button:focus-visible{outline:3px solid var(--sky);outline-offset:3px}
@media (max-width:760px){.wz-stage{flex-direction:column;align-items:center}.wz-say{width:100%}.wz-say::before{display:none}
      .wz-logo{font-size:21px}}
@media (prefers-reduced-motion:reduce){.wz-sprite,.wz-q::after{animation:none}}
""" + sprites + "</style>"


def show(markup, where=st):
    where.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def wezza(action, title, text, edge="--sky", where=st, puzzled=False, slow=False):
    """Dr. Wezza + el speech bubble."""
    show(f"""<div class="wz-stage" style="--edge:var({edge})">
      <div class="wz-window {'wz-q' if puzzled else ''}"><div class="wz-sprite wz-{action} {'slow' if slow else ''}" role="img" aria-label="Dr. Wezza"></div></div>
      <div class="wz-say"><h2>{html.escape(title)}</h2><p>{html.escape(text)}</p></div></div>""", where)


def data_uri(image):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def card(image, title, value="", info="", edge="--line", where=st):
    show(f"""<div class="wz-card" style="--edge:var({edge});--val:var({'--muted' if edge == '--line' else edge})">
      <div class="wz-cap"><span>{html.escape(title)}</span><span class="v">{html.escape(value)}</span></div>
      <img src="{data_uri(image)}" alt="{html.escape(title)}"/>{f'<div class="wz-info">{info}</div>' if info else ''}</div>""", where)


# --------------------------------------------------------------------------------------
# El models
# --------------------------------------------------------------------------------------
@st.cache_data
def gallery():
    return json.loads((GALLERY / "gallery.json").read_text(encoding="utf-8"))


@st.cache_data
def load_image(name):
    return np.array(Image.open(GALLERY / f"{name}.jpg").convert("RGB"))


@st.cache_resource(show_spinner=False)
def get_model(path):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_model_from_checkpoint(path, device)[0], device


@st.cache_data(show_spinner=False)
def predict(slide, run):
    """beyraga3 (mask, live). live = el model eshtaghal delwa2ty, mesh prediction met7afeza."""
    weights = CHECKPOINTS / f"{run}_best.pth"
    if weights.is_file():
        try:
            model, device = get_model(str(weights))
            return predict_mask(model, load_image(slide), device=device), True
        except Exception as e:                       # weights bayza: nekammel bel met7afez, w nektb el sabab
            print(f"{weights.name}: {e}")
    return np.array(Image.open(GALLERY / f"{slide}_{run}.png")), False


def artifact_pct(mask):
    known = mask[mask != 255]                        # 255 = mesh met3allem (fel expert mask bas)
    return 100.0 * np.isin(known, ARTIFACT_CLASS_IDS).mean()


def decision(pct):
    return ("REJECT", "--bad") if pct >= THRESHOLD else ("PASS", "--ok")


def pct_text(pct):
    return f"{np.floor(pct * 10) / 10:.1f}% artifacts"     # floor: 9.97% matetketebsh 10.0% w howa PASS


def found(mask):
    """el artifacts elly fel mask men el akbar lel asghar, zay 'Fold 72%'."""
    known = mask[mask != 255]
    parts = [(100.0 * (known == c).mean(), c) for c in ARTIFACT_CLASS_IDS]
    return [(p, c) for p, c in sorted(parts, reverse=True) if p >= 0.5]


def overlay(image, mask):
    out, hit = image.astype(np.float32), np.isin(mask, ARTIFACT_CLASS_IDS)
    out[hit] = (1 - OVERLAY) * out[hit] + OVERLAY * mask_to_color(mask)[hit]
    return out.astype(np.uint8)


# --------------------------------------------------------------------------------------
# El safahat
# --------------------------------------------------------------------------------------
def go(slide=None):
    st.session_state.slide, st.session_state.reveal, st.session_state.scan = slide, False, slide is not None


def page_pick():
    wezza("welcome", "Hi, I'm Dr. Wezza!", "Pick a slide. I'll check it for folds, bubbles, blur and dark spots before it goes to diagnosis.")
    slides = gallery()
    for title, note, group in (
            ("PICK A SLIDE", "Real patches from the test set. The models never saw them during training.", [s for s in slides if not s["hard"]]),
            ("HARD CASES", "The slides SegFormer struggled with the most. Can you beat it?", [s for s in slides if s["hard"]])):
        show(f'<div class="wz-sec">{title}</div><p class="wz-note">{note}</p>')
        for start in range(0, len(group), 4):
            for col, s in zip(st.columns(4), group[start:start + 4]):
                with col:
                    number = s["id"].split("_")[1]
                    card(load_image(s["id"]), f"SLIDE {number}", s["organ"])
                    st.button("EXAMINE", key=s["id"], on_click=go, args=(s["id"],), width="stretch")


def page_result(slide):
    info = next(s for s in gallery() if s["id"] == slide)
    stage = st.empty()
    if st.session_state.scan:
        with stage.container():
            wezza("scan", "Looking closely...", "Three models are checking every pixel of this slide.")
    start = time.time()
    results = {run: predict(slide, run) for run in MODELS}
    if st.session_state.scan:                        # el animation teban 7atta law el models khelset bsor3a
        time.sleep(max(0.0, 2.2 - (time.time() - start)))
        st.session_state.scan = False

    image, live = load_image(slide), all(r[1] for r in results.values())
    masks = {run: r[0] for run, r in results.items()}
    pct = {run: artifact_pct(m) for run, m in masks.items()}
    verdicts = {run: decision(p)[0] for run, p in pct.items()}
    final, edge = decision(pct[DECIDER])
    top = found(masks[DECIDER])

    with stage.container():
        expert = np.array(Image.open(GALLERY / f"{slide}_expert.png")) if info["expert"] else None
        if st.session_state.reveal and expert is not None:
            truth = decision(artifact_pct(expert))[0]
            # moqarna 3adla: nafs el pixels elly el expert 3allemha bas
            same_area = decision(artifact_pct(np.where(expert == 255, 255, masks[DECIDER])))[0]
            if truth == final:
                wezza("ok", "The expert agrees!", f"We both say {final}.", "--ok")
            elif truth == same_area:
                wezza("idle", "Almost the same", f"In the area the expert marked, we both say {truth}. "
                      "I also found artifacts in the part they left unmarked.", "--amber", slow=True)
            else:
                wezza("idle", "Honk... I got this one wrong.", f"The expert says {truth}, I said {final}. "
                      "Slight blur and faint folds are still my weak spot.", "--amber", puzzled=True, slow=True)
        elif len(set(verdicts.values())) > 1:
            wezza("idle", "The models disagree", f"I trust SegFormer, the best one on our test set. It says {final}.", "--amber", puzzled=True, slow=True)
        elif final == "REJECT":
            wezza("reject", "HONK! REJECT", f"{pct[DECIDER]:.0f}% of this slide is covered by artifacts, mostly {PLURAL[top[0][1]]}. Please scan it again.", edge)
        else:
            wezza("ok", "PASS", "This slide looks clean. It can go on to diagnosis." if pct[DECIDER] < 1 else
                  f"Only {pct[DECIDER]:.0f}% artifacts. That is under the {THRESHOLD:.0f}% limit, so it can go on to diagnosis.", edge)

    buttons = st.columns([1, 1, 1] if expert is not None else [1, 1])
    order = [s["id"] for s in gallery()]
    buttons[0].button("ALL SLIDES", on_click=go, width="stretch")
    buttons[1].button("NEXT SLIDE", on_click=go, args=(order[(order.index(slide) + 1) % len(order)],), width="stretch")
    if expert is not None and buttons[2].button("HIDE EXPERT" if st.session_state.reveal else "SHOW EXPERT ANSWER", width="stretch"):
        st.session_state.reveal = not st.session_state.reveal
        st.rerun()

    show(f'<div class="wz-sec">THE SLIDE AND THE 3 MODELS</div>'
         f'<p class="wz-note">{info["organ"]} tissue. A slide is rejected when artifacts cover {THRESHOLD:.0f}% or more of it. Predictions: {"LIVE" if live else "SAVED"}.</p>')
    cols = st.columns(4)
    card(image, "ORIGINAL", where=cols[0])
    for col, (run, name) in zip(cols[1:], MODELS.items()):
        v, e = decision(pct[run])
        what = ", ".join(f"{SHORT[c]} {p:.0f}%" if p >= 1 else f"{SHORT[c]} &lt;1%" for p, c in found(masks[run])[:2]) or "Nothing found"
        card(overlay(image, masks[run]), name, v, f"{pct_text(pct[run])}<small>{what}</small>", e, col)
    legend = "".join(f'<span><i style="background:rgb{tuple(int(v) for v in DEFAULT_CLASS_COLORS[c])}"></i>{SHORT[c]}</span>' for c in CLASSES_IN_DATA if c)
    show(f'<div class="wz-legend">{legend}</div>')

    if st.session_state.reveal and expert is not None:
        show('<div class="wz-sec">EXPERT ANSWER</div><p class="wz-note">The mask drawn by the pathology experts, next to SegFormer. '
             'Grey is normal tissue. Black was not annotated, so it is not counted.</p>')
        a, b, _ = st.columns([1, 1, 1])
        p = artifact_pct(expert); v, e = decision(p)
        card(mask_to_color(expert), "EXPERT", v, pct_text(p), e, a)
        card(mask_to_color(masks[DECIDER]), "SegFormer", final, pct_text(pct[DECIDER]), edge, b)


for key, default in (("slide", None), ("reveal", False), ("scan", False)):
    st.session_state.setdefault(key, default)
st.markdown(css(), unsafe_allow_html=True)
show('<div class="wz-top"><span class="wz-logo">Wezzo<b>scope</b></span><span class="wz-tag">AI quality control for pathology slides</span></div>')
if st.session_state.slide:
    page_result(st.session_state.slide)
else:
    page_pick()
