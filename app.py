import glob
import io

import numpy as np
import streamlit as st
import torch
from PIL import Image

from model import EDSR

st.set_page_config(page_title="Satellite image super-resolution", page_icon="🛰️", layout="wide")
MAX_SIDE = 200          # bigger inputs are shrunk first, so the free server stays fast


@st.cache_resource      # load the model only once, not on every click
def load_model():
    model = EDSR()
    model.load_state_dict(torch.load("edsr.pt", map_location="cpu"))
    model.eval()
    return model


def psnr(a, b):
    mse = np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


@torch.no_grad()
def run_edsr(small):
    x = torch.from_numpy(np.array(small)).permute(2, 0, 1)[None].float() / 255
    out = load_model()(x).clamp(0, 1)[0]
    return Image.fromarray(out.permute(1, 2, 0).mul(255).round().byte().numpy())


def enhance(image, is_sharp):
    image = image.convert("RGB")
    note = ""
    if is_sharp:
        # Test mode: make our own small copy, so we can compare with the real sharp picture
        original = image.copy()
        if max(original.size) > MAX_SIDE * 4:
            original.thumbnail((MAX_SIDE * 4, MAX_SIDE * 4))
        w, h = (original.width // 4) * 4, (original.height // 4) * 4
        original = original.crop((0, 0, w, h))
        small = original.resize((w // 4, h // 4), Image.BICUBIC)
    else:
        original = None
        small = image.copy()
        if max(small.size) > MAX_SIDE:
            small.thumbnail((MAX_SIDE, MAX_SIDE))
            note = f"Your picture was shrunk to {small.width} x {small.height} first, to keep the demo fast. "

    bicubic = small.resize((small.width * 4, small.height * 4), Image.BICUBIC)
    ai = run_edsr(small)
    if original is not None:
        note += (f"Bicubic PSNR: {psnr(bicubic, original):.2f} dB  |  "
                 f"EDSR PSNR: {psnr(ai, original):.2f} dB  (higher is better)")
    else:
        note += f"Enlarged from {small.width} x {small.height} to {ai.width} x {ai.height}."
    return small, bicubic, ai, original, note


# ------------------------------------------------------------------ the page
st.title("🛰️ Satellite image super-resolution (4x)")
st.write(
    "A small aerial picture goes in, a picture 4 times bigger comes out. The AI model (EDSR) was "
    "trained by me on the UC Merced aerial dataset. Compare it with normal enlarging (bicubic)."
)

source = st.radio("Which picture?", ["Try an example", "Upload my own"], horizontal=True)

image, is_sharp = None, False
if source == "Try an example":
    files = sorted(glob.glob("examples/*_original.png"))
    choice = st.selectbox(
        "Examples from the test set (the model never saw them during training)",
        files,
        format_func=lambda p: p.split("/")[-1].replace("_original.png", ""),
    )
    if choice:
        image, is_sharp = Image.open(choice), True
else:
    uploaded = st.file_uploader("Upload an aerial or satellite picture", type=["png", "jpg", "jpeg"])
    is_sharp = st.checkbox("My picture is sharp: shrink it 4 times first, then compare with my original (test mode)")
    if uploaded is not None:
        image = Image.open(uploaded)

if image is not None and st.button("🚀 Enhance", type="primary"):
    with st.spinner("Enhancing..."):
        small, bicubic, ai, original, note = enhance(image, is_sharp)

    pics = [("Small input", small.resize(ai.size, Image.NEAREST)),
            ("Normal enlarging (bicubic)", bicubic),
            ("AI enlarging (EDSR)", ai)]
    if original is not None:
        pics.append(("Original", original))
    for col, (title, pic) in zip(st.columns(len(pics)), pics):
        col.image(pic, caption=title, width="stretch")
    st.success(note)

    buf = io.BytesIO()
    ai.save(buf, format="PNG")
    st.download_button("Download the AI result", buf.getvalue(), "enhanced.png", "image/png")

st.markdown("---")
st.caption("EDSR model trained from scratch on Google Colab. Code: see the GitHub repository.")