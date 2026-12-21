import base64
from io import BytesIO
from pathlib import Path

import streamlit as st

from model import CLASSES, extract, load_dataset, threshold, decide

@st.cache_resource
def train(signature):
    X, y = load_dataset()
    return X, y, threshold(X, y) if len(X) else 0


ICONS = {"Apple": "🍎", "Banana": "🍌", "Orange": "🍊"}

def uri(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


CLOUD = uri("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='#101c3a' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'><path d='M7 18a5 5 0 1 1 .5-10A6 6 0 0 1 19 10a4 4 0 0 1-1 8M12 20v-8M9 15l3-3 3 3'/></svg>")
LOGO = uri("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><path d='M6 28V14q0-8 8-8h14M72 6h14q8 0 8 8v14M94 72v14q0 8-8 8H72M28 94H14q-8 0-8-8V72' fill='none' stroke='#101c3a' stroke-width='7' stroke-linecap='round'/><path d='M50 36C70 22 82 40 76 60S58 82 50 76C42 82 30 80 24 60S30 22 50 36Z' fill='#e53935'/><path d='M50 36q-1-10 3-17' stroke='#5d4037' stroke-width='4' fill='none'/><path d='M53 27q8-12 21-7-8 13-21 7Z' fill='#43a047'/></svg>")

CSS = """<style>
.stApp {background: radial-gradient(circle at 0 0, #e4f3d6 0 90px, transparent 91px),
  radial-gradient(ellipse 75% 90px at 50% 100%, #d8eec6 0 70%, transparent 100%), #fbfaf4; color: #101c3a;}
header[data-testid="stHeader"], [data-testid="stToolbar"] {display: none;}
.block-container {max-width: 480px; padding: 2rem 1rem;}
.stApp p {color: #101c3a;}
.head {display: flex; align-items: center; justify-content: center; gap: 14px;}
.head img {width: 88px;}
.title {font-size: 46px; font-weight: 800; line-height: 1.1;}
.title span {color: #3a9d3a;}
.sub {font-size: 18px; font-weight: 600; color: #55596a;}
[data-testid="stWidgetLabel"] {display: none;}
[data-testid="stFileUploaderDropzone"] {height: 220px; position: relative; cursor: pointer;
  background: #fbfaf4; border: 2px dashed #9ccc85; border-radius: 26px;}
[data-testid="stFileUploaderDropzone"] > * {opacity: 0;}
[data-testid="stFileUploaderDropzone"]::before {content: "Add an Image";
  position: absolute; inset: 0; padding-top: 112px; text-align: center;
  font: 800 24px/1.8 sans-serif; color: #101c3a; pointer-events: none;
  background: url(CLOUD) center 24px / 96px no-repeat;}
[data-testid="stFileUploaderDropzone"]::after {content: "Drag & Drop or Tap to Upload"; position: absolute;
  bottom: 24px; left: 0; right: 0; text-align: center; color: #7a7d88; font: 500 17px sans-serif; pointer-events: none;}
.card {display: flex; gap: 16px; align-items: center; background: #f3f8ea;
  border: 2px solid #a9d492; border-radius: 26px; padding: 18px; margin: 8px 0;}
.card img {width: 46%; height: auto; border: 6px solid #fff; border-radius: 12px;
  transform: rotate(-4deg); box-shadow: 0 6px 16px #0002;}
.info {flex: 1; text-align: center;}
.pill {background: #dcefcf; border-radius: 30px; padding: 6px 4px; font-weight: 700; color: #2e7d32;}
.name {font-size: 40px; font-weight: 800; margin: 10px auto; width: fit-content; border-bottom: 5px solid #5cb548;}
.conf {background: #fff; border: 1px solid #dbe8d0; border-radius: 16px; padding: 10px 4px; font-weight: 600;}
.try {text-align: center; font-weight: 800; font-size: 19px; margin: 6px 0;}
[data-testid="stHorizontalBlock"] {flex-direction: row; flex-wrap: nowrap;}
[data-testid="stColumn"] {min-width: 0;}
.stButton button {background-color: #fbfaf4; border: 2px solid #d5e6c8; border-radius: 20px;
  height: 110px; font-size: 44px;}
.stButton button p {font-size: 44px;}
.st-key-again button {background: linear-gradient(90deg, #66bb4a, #2e8b3a); border: 0;
  border-radius: 40px; height: 66px;}
.st-key-again button p {color: #fff; font-size: 20px; font-weight: 700;}
/* spacing: one rhythm for the whole page */
.block-container {padding: 2.5rem 1.25rem 2rem;}
[data-testid="stVerticalBlock"] {gap: 1.1rem;}
[data-testid="stElementContainer"]:has(style) {display: none;}
.head {margin-bottom: 8px; gap: 16px;}
.head img {width: 76px;}
.title {font-size: 42px; letter-spacing: -1px;}
.sub {font-size: 16px; margin-top: 4px;}
[data-testid="stFileUploaderDropzone"] {height: 200px;}
[data-testid="stFileUploaderDropzone"]::before {padding-top: 108px; background-position: center 28px; background-size: 80px;}
[data-testid="stFileUploaderDropzone"]::after {bottom: 30px; font-size: 15px;}
.card {margin: 0; padding: 20px; gap: 20px;}
.card img {width: 44%;}
.pill {font-size: 14px; white-space: nowrap;}
.name {font-size: 36px; margin: 14px auto; line-height: 1.3;}
.conf {font-size: 15px;}
.try {margin: 8px 0 0;}
[data-testid="stHorizontalBlock"] {gap: 14px;}
.stButton button {height: 104px;}
.st-key-again {margin-top: 6px;}
.st-key-again button {height: 60px; min-height: 60px;}
</style>""".replace("CLOUD", CLOUD)

st.set_page_config(page_title="FruitLens", page_icon="🍎")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(f"<div class='head'><img src='{LOGO}'><div><div class='title'>Fruit<span>Lens</span></div>"
            "<div class='sub'>Smart Fruit Recognition</div></div></div>", unsafe_allow_html=True)

X, y, limit = train(tuple(sorted((str(p), p.stat().st_mtime) for p in Path("data").glob("*/*"))))
if len(X) == 0:
    st.error("No training images found. Add images to the data folder.")
    st.stop()

state = st.session_state
state.setdefault("round", 0)
state.setdefault("example", None)


def clear_example():
    state.example = None


def pick_example(path):
    state.example = path
    state.round += 1


file = st.file_uploader("Add an Image", type=["jpg", "jpeg", "png"],
                        key=f"up{state.round}", on_change=clear_example)
source = file or state.example

if source:
    data = file.getvalue() if file else Path(source).read_bytes()
    label, conf = decide(extract(BytesIO(data)), X, y, limit)
    pic = base64.b64encode(data).decode()
    if label == "Unknown":
        info = "<div class='pill'>⚠️ Sorry</div><p>This fruit has not been added to the program yet.</p>"
    else:
        info = (f"<div class='pill'>✅ Prediction Result:</div><div class='name'>{label}</div>"
                f"<div class='conf'>📶 Confidence: <b>{conf:.1f}%</b></div>")
    mime = file.type if file else "image/jpeg"
    st.markdown(f"<div class='card'><img src='data:{mime};base64,{pic}'><div class='info'>"
                f"{info}</div></div>", unsafe_allow_html=True)


def reset():
    state.example = None
    state.round += 1


if source:
    st.markdown("<div class='try'>⭐ Try Another Example:</div>", unsafe_allow_html=True)
    order = ["Banana", "Orange", "Apple"]
    for col, fruit in zip(st.columns(3), order):
        found = sorted(Path("examples").glob(f"{fruit}.*"))
        if found:  # show the example photo on its button
            img = base64.b64encode(found[0].read_bytes()).decode()
            st.markdown(f"<style>.st-key-{fruit} button {{background: url(data:image/jpeg;base64,{img}) "
                        f"center / contain no-repeat #fff;}} .st-key-{fruit} p {{opacity: 0;}}</style>",
                        unsafe_allow_html=True)
        col.button(ICONS[fruit], key=fruit, use_container_width=True, disabled=not found,
                   on_click=pick_example, args=(str(found[0]) if found else None,))
    st.button("🔄 Classify Another Image", key="again", use_container_width=True, on_click=reset)
