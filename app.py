"""
Video Steganography Lab - an interactive dashboard for the 3D-DCT method.

Run:  python -m streamlit run app.py
"""
import html
import io
import os
import tempfile
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import stego3d as s

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
ORANGE, BLUE, INK = "#E4572E", "#2A6FDB", "#14213D"

st.set_page_config(page_title="Video Steganography Lab", page_icon="🎬", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1300px;}
.hero {background: linear-gradient(120deg,#14213D 0%,#1E3A6E 60%,#2A6FDB 100%);
       color:#F7F5EF; padding:28px 34px; border-radius:18px; margin-bottom:18px;}
.hero h1 {color:#F7F5EF; margin:0 0 6px 0; font-size:2.3rem;}
.hero p {color:#D6E0F2; margin:0; font-size:1.08rem;}
.step {background:#FFFDF8; border:1px solid #E6E0D2; border-top:5px solid #E4572E;
       border-radius:14px; padding:16px 16px 10px 16px; height:100%;}
.step b {font-size:1.05rem;} .step .n {font-size:1.6rem; font-weight:800; color:#E4572E;}
.note {background:#EEF3FC; border-left:5px solid #2A6FDB; padding:12px 16px; border-radius:8px;}
.warn {background:#FFF4E5; border-left:5px solid #E4572E; padding:12px 16px; border-radius:8px;}
.secret {background:#0C1529; color:#7EE0C3; font-family:Consolas,monospace; font-size:1.15rem;
         padding:18px 22px; border-radius:12px; white-space:pre-wrap; word-break:break-word;}
.garbage {background:#0C1529; color:#F2A0A0; font-family:Consolas,monospace; font-size:1.05rem;
         padding:18px 22px; border-radius:12px; word-break:break-all;}
div[data-testid="stMetric"] {background:#FFFDF8; border:1px solid #E6E0D2; border-radius:14px; padding:12px 16px;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def rgb(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def load_video(path, max_frames, max_width):
    """Read up to max_frames frames, downscale to max_width, crop to multiples of 8."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if w > max_width:
            f = cv2.resize(f, (max_width, int(round(h * max_width / w))), interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    if not frames:
        return None, fps
    v = np.stack(frames)
    t = (len(v) // s.B) * s.B
    h = (v.shape[1] // s.B) * s.B
    w = (v.shape[2] // s.B) * s.B
    return np.ascontiguousarray(v[:t, :h, :w]), fps


def save_upload(upload):
    suffix = os.path.splitext(upload.name)[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(upload.getbuffer())
    tmp.close()
    return tmp.name


def video_bytes(frames, fps):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".avi")
    tmp.close()
    vw = cv2.VideoWriter(tmp.name, cv2.VideoWriter_fourcc(*"FFV1"), fps,
                         (frames.shape[2], frames.shape[1]))
    for f in frames:
        vw.write(f)
    vw.release()
    with open(tmp.name, "rb") as fh:
        data = fh.read()
    os.remove(tmp.name)
    return data


def preview_gif(a, b, max_frames=48):
    step = max(1, len(a) // max_frames)
    scale = min(1.0, 300 / a.shape[2])
    ims = []
    for i in range(0, len(a), step):
        x, y = rgb(a[i]), rgb(b[i])
        if scale < 1:
            size = (int(x.shape[1] * scale), int(x.shape[0] * scale))
            x, y = cv2.resize(x, size), cv2.resize(y, size)
        bar = np.full((x.shape[0], 6, 3), 255, np.uint8)
        ims.append(Image.fromarray(np.hstack([x, bar, y])))
    buf = io.BytesIO()
    ims[0].save(buf, format="GIF", save_all=True, append_images=ims[1:], duration=90, loop=0)
    return buf.getvalue()


def cube_figure(frames, n_slices=7):
    fig = plt.figure(figsize=(8, 5.2), dpi=110)
    ax = fig.add_subplot(projection="3d")
    step = max(1, frames.shape[2] // 80)
    for t in np.linspace(0, len(frames) - 1, n_slices).astype(int):
        img = rgb(frames[t])[::step, ::step] / 255.0
        h, w = img.shape[:2]
        X, Z = np.meshgrid(np.arange(w), np.arange(h)[::-1])
        ax.plot_surface(X, np.full_like(X, t, dtype=float), Z, facecolors=img,
                        rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)
    ax.set_xlabel("x (width)"); ax.set_ylabel("t (frame)"); ax.set_zlabel("y (height)")
    ax.view_init(elev=18, azim=-62); ax.set_box_aspect((1.3, 1.6, 1))
    fig.tight_layout()
    return fig


def qim_figure(c, bit, delta):
    lo, hi = -2.5 * delta, 2.5 * delta
    fig, ax = plt.subplots(figsize=(10, 2.1), dpi=110)
    ax.axhline(0, color="#999", lw=1)
    k = np.arange(np.floor(lo / delta) - 1, np.ceil(hi / delta) + 2)
    for m in k * delta:
        if lo <= m <= hi:
            ax.plot([m, m], [-0.35, 0.35], color=BLUE, lw=3)
            ax.text(m, 0.5, "0", ha="center", color=BLUE, fontsize=12, weight="bold")
        h = m + delta / 2
        if lo <= h <= hi:
            ax.plot([h, h], [-0.35, 0.35], color=ORANGE, lw=3)
            ax.text(h, 0.5, "1", ha="center", color=ORANGE, fontsize=12, weight="bold")
    off = bit * delta / 2
    new = delta * np.round((c - off) / delta) + off
    ax.scatter([c], [0], s=160, color="#888", zorder=5, label=f"original c = {c:.1f}")
    ax.scatter([new], [0], s=220, marker="*", color=INK, zorder=6, label=f"new c' = {new:.1f}")
    ax.annotate("", xy=(new, -0.15), xytext=(c, -0.15),
                arrowprops=dict(arrowstyle="->", color=INK, lw=2))
    ax.set_xlim(lo, hi); ax.set_ylim(-0.8, 0.9); ax.set_yticks([])
    ax.legend(loc="lower right", ncol=2, frameon=False)
    for sp in ["left", "right", "top"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig, new


def show_png(name, caption):
    p = os.path.join(RES, name)
    if os.path.exists(p):
        st.image(p, caption=caption, width="stretch")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    key = st.number_input("🔑 Secret key", min_value=0, max_value=2**31 - 1, value=1234, step=1,
                          help="Shuffles where the bits go. The same key is needed to extract.")
    carriers = st.radio("🧊 Carrier set", ["ac", "dc"], horizontal=True,
                        format_func=lambda c: {"ac": "temporal-AC", "dc": "temporal-DC"}[c],
                        help="temporal-AC (w ≥ 1): exact at Δ = 24. temporal-DC (w = 0): much less flicker and "
                             "survives frame blending, needs Δ ≥ 32.")
    delta = st.slider("💪 Strength Δ (QIM step)", 8, 48, int(s.DEFAULT_DELTA[carriers]), 4,
                      help="Bigger = more robust but more visible. Smaller = more invisible but fragile.")
    if carriers == "dc" and delta < 32:
        st.warning("temporal-DC carriers need Δ ≥ 32 for exact decoding in colour video.")
    dither = st.checkbox("🎲 Key dither", value=True,
                         help="Shifts every QIM ruler by a secret offset, so the coefficients do not reveal "
                              "the hidden lattice. Recommended.")
    repeat = st.select_slider("🔁 Repetition (error correction)", options=[1, 3, 5, 7], value=s.REPEAT,
                              help="Each bit is written this many times; a majority vote fixes errors.")
    st.divider()
    st.subheader("🎞️ Video limits")
    max_frames = st.slider("Max frames used", 16, 240, 64, 8,
                           help="Longer videos are cut to keep it fast.")
    max_width = st.slider("Max width (px)", 160, 960, 320, 32,
                          help="Wider videos are downscaled to keep it fast.")
    st.caption("Extraction must use the **same key, carrier set, Δ, repetition and dither** as hiding.")


# ------------------------------------------------------------------ header
st.markdown("""
<div class="hero">
<h1>🎬 Video Steganography Lab</h1>
<p>Hide a secret message inside a video treated as a 3D cube <b>V(x, y, t)</b>, using the 3D-DCT and QIM.
The video looks the same, and only the right key can read the message.</p>
</div>
""", unsafe_allow_html=True)

tab_learn, tab_hide, tab_extract, tab_robust = st.tabs(
    ["📖 How it works", "🔒 Hide a message", "🔓 Extract a message", "🛡️ Robustness test"])


# ================================================================== LEARN
with tab_learn:
    st.subheader("1 · What is steganography?")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""<div class="step"><b>🔐 Cryptography</b><br>
The message is visible but unreadable, e.g. <code>x7#kQ!9z</code>.<br>
Its strange look <b>draws attention</b>.</div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="step" style="border-top-color:#2A9D8F"><b>🕵️ Steganography</b><br>
The message hides inside an ordinary image, sound or video.<br>
<b>Nobody knows a message exists.</b></div>""", unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="note">Video is the largest carrier: thousands of frames give far more room '
                'than a single image. The two can be combined: encrypt first, then hide.</div>',
                unsafe_allow_html=True)

    st.subheader("2 · A video is a 3D cube")
    a, b = st.columns([1, 1.3])
    with a:
        st.markdown("""
Every frame is a 2D image with **width x** and **height y**.
Stack the frames along **time t** and you get a 3D volume:

$$V(x, y, t)$$

Instead of hiding data in each frame on its own, we treat the whole video as one block.
That lets us spread the message across **space and time together**, which makes it
harder to see and harder to detect.
""")
    with b:
        show_png("fig_cube.png", "The demo video drawn as a 3D volume")

    st.subheader("3 · The pipeline")
    steps = [("1", "Split", "Cut the video into cubes of 8×8 pixels × 8 frames."),
             ("2", "3D-DCT", "Turn each cube into spatial + temporal frequencies."),
             ("3", "Hide (QIM)", "Snap 4 mid-frequency coefficients per cube to encode bits."),
             ("4", "Inverse DCT", "Go back from frequencies to pixels."),
             ("5", "Lossless save", "Save as FFV1 AVI so no bit is lost.")]
    cols = st.columns(5)
    for col, (n, t, d) in zip(cols, steps):
        col.markdown(f'<div class="step"><div class="n">{n}</div><b>{t}</b><br>{d}</div>',
                     unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="note"><b>Blind extraction:</b> reading the message repeats steps 1–2 and '
                'checks the same coefficients. It needs only the stego video and the key, '
                '<b>not the original video</b>.</div>', unsafe_allow_html=True)

    st.subheader("4 · Where do the bits go?")
    a, b = st.columns([1.2, 1])
    with a:
        show_png("fig_dct.png", "3D-DCT of one 8×8×8 cube; stars = where bits are hidden")
    with b:
        st.markdown(f"""
After the 3D-DCT, each cube becomes 512 frequency coefficients:

- **Low frequencies** hold the overall picture → changing them is visible.
- **High frequencies** are fine detail → lost to noise and compression.
- **Mid frequencies with a time component** ⭐ → the sweet spot.
  The eye is poor at noticing tiny changes *over time*.

Current carrier set (**{'temporal-AC' if carriers == 'ac' else 'temporal-DC'}**), positions `(t, y, x)` =
{', '.join(str(p) for p in s.CARRIERS[carriers])}.
- **temporal-AC** (t > 0): the hidden pattern changes from frame to frame inside each cube.
- **temporal-DC** (t = 0): the pattern is identical in all 8 frames of a cube → about 80 % less flicker,
  and it survives frame blending far better (see the paper's benchmark).
Only the brightness channel **Y** is changed; colour is untouched.
""")

    st.subheader("5 · QIM: the secret ruler (try it!)")
    st.markdown("Imagine a ruler with marks every **Δ**. Full marks mean **0**, half-way marks mean **1**. "
                "To hide a bit we move the coefficient to the nearest matching mark. "
                "To read it we simply check which kind of mark it is closest to.")
    q1, q2, q3 = st.columns([2, 1, 1])
    c_val = q1.slider("Original coefficient c", float(-2 * delta), float(2 * delta), float(0.37 * delta), 0.5)
    bit = q2.radio("Bit to hide", [0, 1], horizontal=True)
    fig, new = qim_figure(c_val, bit, delta)
    q3.metric("Change made", f"{abs(new - c_val):.1f}", help="Always at most Δ/2")
    st.pyplot(fig, width="stretch")
    st.latex(r"c' = \Delta \cdot \mathrm{round}\!\left(\frac{c - b\,\Delta/2}{\Delta}\right) + b\,\frac{\Delta}{2}")
    st.markdown(f"""
Three layers of protection work together:

| Layer | What it does |
|---|---|
| **QIM (Δ = {delta})** | Encodes each bit by snapping a coefficient; the change is at most Δ/2 = {delta/2:g}. |
| **Secret key ({key})** | Seeds a random shuffle of all carrier positions. A wrong key reads the wrong places. |
| **Repetition ×{repeat}** | Each bit is stored {repeat} times in scattered cubes; a majority vote fixes errors. |
| **Key dither ({'on' if dither else 'off'})** | Shifts every ruler by a secret random offset, so an observer cannot see the QIM marks. |
""")

    st.subheader("6 · How we measure success")
    m1, m2, m3 = st.columns(3)
    m1.markdown('<div class="step"><b>PSNR (dB)</b><br>How close the stego video is to the original. '
                '<b>Above 40 dB</b> is invisible to the eye; ours is about 52 dB.</div>', unsafe_allow_html=True)
    m2.markdown('<div class="step"><b>Bit error rate</b><br>The share of message bits read wrongly. '
                '0% means the message comes back exactly.</div>', unsafe_allow_html=True)
    m3.markdown('<div class="step"><b>Capacity</b><br>How many bytes fit: '
                '4 bits per cube ÷ repetition. Longer and bigger videos hold more.</div>', unsafe_allow_html=True)

    st.subheader("7 · Research this builds on")
    st.markdown("""
- A. T. Thahab, *Three Dimensional DCT and Temporal Secondary Clustering Based Video Steganography*,
  Kufa Journal of Engineering 6(2), 90–100, 2015. → hiding in the temporal 3D-DCT domain.
- J. Kunhoth et al., *Video steganography: recent advances and challenges*,
  Multimedia Tools and Applications 82, 2023. → review of two decades of methods.

**What this project adds:** QIM blind extraction, key-based scrambling, repetition error correction,
and a robustness test against noise.

<div class="warn"><b>Known limit:</b> the stego video must stay lossless (FFV1 AVI). Re-compression by
YouTube or WhatsApp (H.264) has not been tested and is expected to destroy most bits.</div>
""", unsafe_allow_html=True)


# ================================================================== HIDE
with tab_hide:
    st.subheader("Step 1 · Choose a cover video")
    src = st.radio("Source", ["📤 Upload my own video", "🎨 Use the built-in demo video"], horizontal=True)
    cover, fps, cover_name = None, 20, None
    if src.startswith("📤"):
        up = st.file_uploader("Upload a video (MP4, AVI, MOV, MKV, WEBM)",
                              type=["mp4", "avi", "mov", "mkv", "webm", "m4v"])
        if up is not None:
            path = save_upload(up)
            with st.spinner("Reading video…"):
                cover, fps = load_video(path, max_frames, max_width)
            os.remove(path)
            cover_name = up.name
            if cover is None or len(cover) < s.B:
                st.error("Could not read at least 8 frames from this file. Try another video.")
                cover = None
            elif up.name.lower().endswith((".mp4", ".webm", ".m4v")):
                with st.expander("▶️ Play the uploaded video"):
                    st.video(up)
    else:
        demo_path = os.path.join(RES, "cover.avi")
        if not os.path.exists(demo_path):
            os.makedirs(RES, exist_ok=True)
            s.make_cover_video(demo_path)
        cover, fps = load_video(demo_path, max_frames, max_width)
        cover_name = "demo cover.avi"

    if cover is not None:
        cap = s.capacity_bytes(cover.shape, repeat)
        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Frames used", len(cover))
        i2.metric("Resolution", f"{cover.shape[2]}×{cover.shape[1]}")
        i3.metric("8×8×8 cubes", f"{(len(cover)//8)*(cover.shape[1]//8)*(cover.shape[2]//8):,}")
        i4.metric("Capacity", f"{cap:,} bytes")
        st.image(rgb(cover[0]), caption=f"First frame of {cover_name}", width=420)
        with st.expander("🧊 See this video as a 3D cube"):
            st.pyplot(cube_figure(cover), width="stretch")

        st.subheader("Step 2 · Write the secret message")
        msg = st.text_area("Secret message (any language)",
                           "Hello Doctor! This message is hidden inside the video cube. 🎬", height=110)
        used = len(msg.encode("utf-8"))
        st.progress(min(1.0, used / max(cap, 1)), text=f"{used} / {cap} bytes used")

        st.subheader("Step 3 · Hide it")
        if st.button("🔒 Hide message in video", type="primary", disabled=(used == 0 or used > cap)):
            t0 = time.time()
            with st.spinner("Running 3D-DCT, embedding bits, inverse transform…"):
                stego = s.hide(cover, msg, int(key), delta, repeat, carriers, dither)
                check = s.extract(stego, int(key), delta, repeat, carriers, dither)
                data = video_bytes(stego, fps)
            st.session_state.update(cover=cover, stego=stego, msg=msg, fps=fps, data=data,
                                    check=check, secs=time.time() - t0,
                                    settings=(int(key), delta, repeat, carriers, dither))
        if used > cap:
            st.error("The message is longer than the capacity. Use more frames, a wider video, "
                     "or less repetition (sidebar).")

    if "stego" in st.session_state and cover is not None and st.session_state["cover"].shape == cover.shape:
        cv_, sg = st.session_state["cover"], st.session_state["stego"]
        st.divider()
        st.subheader("✅ Result")
        ok = st.session_state["check"] == st.session_state["msg"]
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("PSNR", f"{s.psnr(cv_, sg):.2f} dB", "invisible" if s.psnr(cv_, sg) > 40 else "visible",
                  delta_color="normal" if s.psnr(cv_, sg) > 40 else "inverse")
        r2.metric("Max pixel change", f"{np.abs(cv_.astype(int) - sg.astype(int)).max()} / 255")
        r3.metric("Bytes hidden", len(st.session_state["msg"].encode()))
        r4.metric("Self-check", "✔ exact" if ok else "✘ mismatch")
        st.caption(f"Done in {st.session_state['secs']:.1f} s. Key {st.session_state['settings'][0]}, "
                   f"Δ = {st.session_state['settings'][1]}, repetition ×{st.session_state['settings'][2]}, "
                   f"carriers {st.session_state['settings'][3]}, dither {'on' if st.session_state['settings'][4] else 'off'}.")

        st.markdown("**Can you see the difference?** Original (left) vs stego (right):")
        st.image(preview_gif(cv_, sg), width="content")

        st.markdown("**Frame by frame**")
        t = st.slider("Frame", 0, len(cv_) - 1, min(20, len(cv_) - 1))
        amp = st.select_slider("Amplify difference", [1, 10, 20, 40, 80], value=40)
        diff = np.abs(cv_[t].astype(int) - sg[t].astype(int)).max(2)
        f1, f2, f3 = st.columns(3)
        f1.image(rgb(cv_[t]), caption="Original", width="stretch")
        f2.image(rgb(sg[t]), caption="With hidden message", width="stretch")
        f3.image(np.clip(diff * amp, 0, 255).astype(np.uint8), caption=f"Difference ×{amp}",
                 width="stretch")

        st.markdown("**Quality of every frame (PSNR, dB)**")
        st.line_chart(pd.DataFrame({"PSNR (dB)": [s.psnr(cv_[i], sg[i]) for i in range(len(cv_))],
                                    "40 dB threshold": 40.0}), color=[BLUE, ORANGE])

        st.download_button("💾 Download stego video (lossless FFV1 .avi)", st.session_state["data"],
                           file_name="stego.avi", mime="video/x-msvideo", type="primary")
        st.markdown('<div class="warn">Keep the file as it is. Converting it to MP4 or sending it '
                    'through WhatsApp re-compresses it and can destroy the hidden bits.</div>',
                    unsafe_allow_html=True)


# ================================================================== EXTRACT
with tab_extract:
    st.subheader("Read a hidden message")
    st.markdown("Only the **stego video** and the **secret key** are needed. "
                "Settings (key, carrier set, Δ, repetition, dither, frame and width limits) must match the ones used for hiding.")
    choices = ["📤 Upload a stego video (.avi)"]
    if "stego" in st.session_state:
        choices.insert(0, "🎞️ Use the video I just created")
    which = st.radio("Stego video", choices, horizontal=True)
    stego_v = None
    if which.startswith("🎞️"):
        stego_v = st.session_state["stego"]
    else:
        up2 = st.file_uploader("Upload stego.avi", type=["avi"], key="up2")
        if up2 is not None:
            p = save_upload(up2)
            stego_v, _ = load_video(p, max_frames, max_width)
            os.remove(p)
    k2 = st.number_input("🔑 Key to try", min_value=0, max_value=2**31 - 1, value=int(key), step=1)
    if stego_v is not None and st.button("🔓 Extract", type="primary"):
        with st.spinner("Reading bits from the 3D-DCT domain…"):
            out = s.extract(stego_v, int(k2), delta, repeat, carriers, dither)
        printable = sum(ch.isprintable() for ch in out) / max(len(out), 1)
        if out and printable > 0.9:
            st.success("Message found:")
            st.markdown(f'<div class="secret">{html.escape(out)}</div>', unsafe_allow_html=True)
        else:
            st.error("No readable message. Wrong key or settings, or the video was re-compressed.")
            shown = "".join(ch if ch.isprintable() else "·" for ch in out[:200])
            st.markdown(f'<div class="garbage">{html.escape(shown) or "(empty)"}</div>', unsafe_allow_html=True)
        st.caption("Try changing the key by 1 to see that a wrong key gives only noise.")


# ================================================================== ROBUSTNESS
with tab_robust:
    st.subheader("Does the message survive noise?")
    st.markdown("We add random Gaussian noise to the stego video and measure how many bits are read "
                "wrongly, **with and without** the repetition error correction.")
    if "stego" not in st.session_state:
        st.info("First hide a message in the **🔒 Hide a message** tab.")
    else:
        sigmas = st.multiselect("Noise levels (standard deviation, in pixel levels)",
                                [0, 1, 2, 3, 4, 5, 6, 8, 10], default=[0, 1, 2, 3, 4, 5, 6])
        if st.button("🛡️ Run robustness test", type="primary") and sigmas:
            kk, dd, rr, cc, di = st.session_state["settings"]
            sg = st.session_state["stego"]
            bits = s.text_to_bits(st.session_state["msg"])
            rng = np.random.default_rng(0)
            rows = []
            bar = st.progress(0.0)
            for i, sig in enumerate(sorted(sigmas)):
                noisy = np.clip(sg + rng.normal(0, sig, sg.shape), 0, 255).astype(np.uint8)
                dec, raw = s.extract_bits(noisy, kk, len(bits), dd, rr, cc, di)
                rows.append({"noise": sig,
                             "without correction (%)": 100 * (raw != np.repeat(bits, rr)).mean(),
                             f"with repetition ×{rr} (%)": 100 * (dec != bits).mean(),
                             "PSNR after noise (dB)": s.psnr(st.session_state["cover"], noisy)})
                bar.progress((i + 1) / len(sigmas))
            df = pd.DataFrame(rows).set_index("noise")
            st.line_chart(df.iloc[:, :2], color=[ORANGE, BLUE])
            st.dataframe(df.style.format("{:.2f}"), width="stretch")
            st.markdown('<div class="note">Error correction works when the noise is moderate. '
                        'A larger Δ or more repetition (sidebar) makes the message stronger, '
                        'at the cost of quality or capacity.</div>', unsafe_allow_html=True)
