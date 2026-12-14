"""Paper figures from bench/results/bench.json.  Run: python bench/figs.py
Also writes bench/results/margin.json (carrier deviation from the QIM lattice after integer rounding)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.fft import dct, dctn

sys.path.insert(0, os.path.dirname(__file__))
import core
import vio
from run_bench import DATA, SEQS, KEY, R, DELTA, NBITS, FRAMES

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
J = json.load(open(os.path.join(OUT, "bench.json")))

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix",
                     "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"lsb": "#7A7A7A", "dct2": "#E69F00", "dct3": "#0072B2", "dc": "#009E73", "lowfreq": "#D55E00"}
NAME = {"lsb": "Spatial LSB", "dct2": "2D-DCT QIM (frame-wise)", "dct3": "3D-AC QIM (ours, w ≥ 1)",
        "dc": "3D-DC QIM (ours, w = 0)"}
SHORT = {"lsb": "LSB", "dct2": "2D-DCT", "dct3": "3D-AC", "dc": "3D-DC"}
NICE = {"akiyo": "Akiyo", "news": "News", "hall_monitor": "Hall", "container": "Container",
        "foreman": "Foreman", "coastguard": "Coastguard", "bus": "Bus", "mobile": "Mobile"}
METH4 = ["lsb", "dct2", "dct3", "dc"]
W1, W2 = 3.45, 7.1  # IEEE single / double column widths (inches)
BITS = np.random.default_rng(1).integers(0, 2, NBITS).astype(np.uint8)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load(s, n=FRAMES):
    return vio.read_y4m(os.path.join(DATA, f"{s}_cif.y4m"), n)


def emb(m, Y, bits=BITS):
    if m == "dc":
        return core.embed3(Y, bits, KEY, DELTA, R, "static")
    return core.embed(m, Y, bits, KEY, DELTA, R)


def ber_of(m, s, a):
    if m == "dc":
        return J["dc"]["e2"][s][a]["ber"]
    if a.startswith("tmean"):
        return J["e6_temporal"][s][m][a]["ber"]
    return J["e2_attacks"][s][m][a]["ber"]


# 1 ------------------------------------------------------------- framework diagram
def framework():
    fig, ax = plt.subplots(figsize=(W2, 2.75))
    ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")

    def box(x, y, w, h, text, fc, fs=7.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=fc, ec="#14213D", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#14213D"))

    xs = [0, 16.5, 33, 49.5, 66, 82.5]
    bw = 15
    ax.text(0, 42.2, "(a) Embedding", fontsize=8.5, weight="bold")
    labels = ["Cover video\n(YUV 4:2:0)", "Y volume split\ninto 8×8×8\ncubes", "3D-DCT\n(orthonormal)",
              "Dithered QIM on\n4 carriers per cube", "Inverse 3D-DCT,\nround, clip", "Stego video\n(lossless)"]
    for i, (x, l) in enumerate(zip(xs, labels)):
        box(x + 0.5, 21, bw, 11, l, "#FCE9DF" if i == 3 else "#E8F0FB")
        if i:
            arrow(xs[i - 1] + bw + 0.9, 26.5, x + 0.2, 26.5)
    box(16.8, 35.2, 30, 5.0, "message → UTF-8 bits\n→ 32-bit header → repeat × r", "#FFF8E5", 7)
    box(68.5, 35.2, 28, 5.0, "secret key K →\nslot permutation + dither", "#FFF8E5", 7)
    arrow(47.2, 37.7, 55, 32.6); arrow(68.3, 37.7, 61, 32.6)

    ax.text(0, 16.6, "(b) Blind extraction (no cover video needed)", fontsize=8.5, weight="bold")
    labels2 = ["Received\nvideo", "Y volume\n8×8×8 cubes", "3D-DCT", "Subtract dither,\nnearest lattice",
               "Majority vote\nover r copies", "Read header,\ndecode UTF-8"]
    for i, (x, l) in enumerate(zip(xs, labels2)):
        box(x + 0.5, 1, bw, 11, l, "#FCE9DF" if i in (3, 4) else "#E8F0FB")
        if i:
            arrow(xs[i - 1] + bw + 0.9, 6.5, x + 0.2, 6.5)
    save(fig, "fig_framework.png")


# 2 ------------------------------------------------------------- dataset thumbnails
def dataset():
    fig, axs = plt.subplots(2, 4, figsize=(W2, 2.55))
    for ax, s in zip(axs.ravel(), SEQS):
        Y, U, V, _ = load(s, 1)
        u = np.repeat(np.repeat(U[0], 2, 0), 2, 1).astype(float) - 128
        v = np.repeat(np.repeat(V[0], 2, 0), 2, 1).astype(float) - 128
        y = Y[0].astype(float)
        rgb = np.stack([y + 1.402 * v, y - 0.344 * u - 0.714 * v, y + 1.772 * u], -1)
        ax.imshow(np.clip(rgb, 0, 255).astype(np.uint8)); ax.axis("off")
        ax.set_title(NICE[s], fontsize=9, pad=2)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_dataset.png")


# 3 ------------------------------------------------------------- temporal basis + carrier sets
def basis():
    fig = plt.figure(figsize=(W2, 2.45))
    ax = fig.add_subplot(1, 2, 1)
    t = np.arange(8)
    for w, c in zip(range(4), ["#009E73", "#0072B2", "#56B4E9", "#E69F00"]):
        e = np.zeros(8); e[w] = 1
        ax.plot(t + 1, dct(e, type=3, norm="ortho"), "o-", color=c, lw=1.6, ms=3.5, label=f"w = {w}")
    ax.axhline(0, color="#bbb", lw=0.6)
    ax.set_xlabel("frame index within the cube"); ax.set_ylabel("basis amplitude")
    ax.set_title("(a) 1-D temporal DCT basis functions")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=7)
    ax.set_ylim(-0.75, 0.6)

    ax = fig.add_subplot(1, 2, 2, projection="3d")
    g = np.arange(8)
    W_, V_, U_ = np.meshgrid(g, g, g, indexing="ij")
    ax.scatter(U_.ravel(), W_.ravel(), V_.ravel(), s=2, c="#C9D3E6", alpha=0.35, depthshade=False)
    Pa, Pd = np.array(core.POS3["proposed"]), np.array(core.POS3["static"])
    ax.scatter(Pa[:, 2], Pa[:, 0], Pa[:, 1], s=60, marker="*", c=COL["dct3"], edgecolors="k", lw=0.4,
               depthshade=False, label="3D-AC carriers (w ≥ 1)")
    ax.scatter(Pd[:, 2], Pd[:, 0], Pd[:, 1], s=34, marker="^", c=COL["dc"], edgecolors="k", lw=0.4,
               depthshade=False, label="3D-DC carriers (w = 0)")
    ax.scatter([0], [0], [0], s=40, c="#14213D", depthshade=False, label="DC coefficient")
    ax.set_xlabel("u (horiz.)", labelpad=-6); ax.set_ylabel("w (temporal)", labelpad=-6)
    ax.set_zlabel("v (vert.)", labelpad=-7)
    ax.tick_params(pad=-3, labelsize=6.5)
    ax.view_init(elev=20, azim=-55)
    ax.set_title("(b) carrier positions in an 8×8×8 3D-DCT cube", pad=0)
    ax.legend(loc="upper left", fontsize=6.5, frameon=False)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_basis.png")


# 4 ------------------------------------------------------------- visual comparison + x-t slices
def visual():
    Y, U, V, _ = load("foreman")
    t = 30
    fig, axs = plt.subplots(1, 5, figsize=(W2, 1.55))
    axs[0].imshow(Y[t], cmap="gray", vmin=0, vmax=255); axs[0].set_title("Cover (Foreman, frame 31)", fontsize=7.5)
    for ax, m in zip(axs[1:], METH4):
        r = emb(m, Y)[t].astype(int) - Y[t].astype(int)
        ax.imshow(r, cmap="RdBu_r", vmin=-4, vmax=4)
        ax.set_title(f"{SHORT[m]} residual", fontsize=7.5)
    for ax in axs:
        ax.axis("off")
    fig.tight_layout(pad=0.2)
    save(fig, "fig_visual.png")


def xt_slice():
    """x-t slice (row 150, first 32 frames) of the embedding residual: the video seen as a cube."""
    Y, U, V, _ = load("foreman")
    row, T = 150, 32
    fig, axs = plt.subplots(1, 3, figsize=(W2, 1.5), sharey=True)
    for ax, m in zip(axs, ["dct2", "dct3", "dc"]):
        r = (emb(m, Y).astype(int) - Y.astype(int))[:T, row, :]
        ax.imshow(r, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto", interpolation="nearest")
        ax.set_title(f"({'abc'[['dct2', 'dct3', 'dc'].index(m)]}) {SHORT[m]}: residual in the x–t plane", fontsize=7.5)
        ax.set_xlabel("x (pixel column)", fontsize=7.5)
        for k in range(8, T, 8):
            ax.axhline(k - 0.5, color="#333", lw=0.4, ls=":")
    axs[0].set_ylabel("t (frame)", fontsize=7.5)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_xt.png")


# 5 ------------------------------------------------------------- attacks
def attacks():
    names = [("none", "None"), ("gauss_s2", "Gauss\nσ=2"), ("gauss_s5", "Gauss\nσ=5"),
             ("saltpepper_1pct", "S&P\n1%"), ("brightness_+20", "Bright.\n+20"),
             ("mean_3x3", "Mean\n3×3"), ("median_3x3", "Median\n3×3"),
             ("tmean2", "Temporal\nblend 2"), ("tmean3", "Temporal\nblend 3"),
             ("h264_crf18", "H.264\nCRF18"), ("h264_crf23", "H.264\nCRF23"), ("h265_crf23", "H.265\nCRF23")]
    x = np.arange(len(names)); w = 0.21
    fig, ax = plt.subplots(figsize=(W2, 2.35))
    for i, m in enumerate(METH4):
        vals = [np.mean([ber_of(m, s, a) for s in SEQS]) for a, _ in names]
        ax.bar(x + (i - 1.5) * w, vals, w, color=COL[m], label=NAME[m])
    ax.axvspan(6.5, 8.5, color="#009E73", alpha=0.07, lw=0)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in names], fontsize=7)
    ax.set_ylabel("BER after decoding (%)"); ax.axhline(50, color="#999", ls=":", lw=0.8)
    ax.text(len(names) - 0.55, 51, "chance (50%)", ha="right", fontsize=7, color="#666")
    ax.legend(ncol=4, frameon=False, loc="upper left", fontsize=7, bbox_to_anchor=(0, 1.13))
    ax.set_ylim(0, 56)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig_attacks.png")


def temporal_per_seq():
    x = np.arange(len(SEQS)); w = 0.21
    fig, ax = plt.subplots(figsize=(W1, 2.15))
    for i, m in enumerate(METH4):
        ax.bar(x + (i - 1.5) * w, [ber_of(m, s, "tmean3") for s in SEQS], w, color=COL[m], label=SHORT[m])
    ax.set_xticks(x); ax.set_xticklabels([NICE[s] for s in SEQS], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("BER (%)"); ax.set_ylim(0, 62); ax.set_yticks([0, 10, 20, 30, 40, 50]); ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=4, columnspacing=0.8, handlelength=1.2)
    save(fig, "fig_temporal.png")


def detect():
    h = J["e8_hist_foreman"]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 1.9), sharey=True)
    bins = np.arange(-72, 72.5, 1.0)
    for ax, k, t, c in zip(axs, ["cover", "qim", "dithered"],
                           ["(a) cover", "(b) plain QIM, Δ = 24", "(c) key-dithered QIM, Δ = 24"],
                           ["#7A7A7A", "#D55E00", "#0072B2"]):
        ax.hist(np.array(h[k]), bins=bins, color=c, alpha=0.9)
        ax.set_title(t); ax.set_xlabel("carrier coefficient value")
        st = J["e8_detectability"]["foreman"][k]
        ax.text(0.97, 0.92, f"ρ = {st:.3f}", transform=ax.transAxes, ha="right", fontsize=8)
        ax.set_yscale("log")
    axs[0].set_ylabel("count (log)")
    fig.tight_layout(pad=0.4)
    save(fig, "fig_detect.png")


# 6 ------------------------------------------------------------- strength trade-off
def tradeoff():
    series = [("3D-AC (w ≥ 1)", J["e3_delta_sweep"]["proposed"], COL["dct3"]),
              ("3D-DC (w = 0)", J["dc"]["e3"], COL["dc"])]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3))
    for lab, e3, c in series:
        ds = sorted(e3, key=float)
        ps = [e3[d]["psnr"] for d in ds]
        axs[0].plot(ps, [e3[d]["ber_s5"] for d in ds], "o-", color=c, lw=1.5, ms=3.5, label=lab)
        if c == COL["dct3"]:
            for d, p_, b_ in zip(ds, ps, [e3[d]["ber_s5"] for d in ds]):
                axs[0].annotate(f"Δ={int(float(d))}", (p_, b_), fontsize=6, xytext=(3, 3), textcoords="offset points")
        for crf, ls in [("ber_crf18", "-"), ("ber_crf23", "--"), ("ber_crf28", ":")]:
            axs[1].plot(ps, [e3[d][crf] for d in ds], marker="o", ls=ls, color=c, lw=1.3, ms=2.8,
                        label=f"{lab}, CRF {crf[-2:]}")
    axs[0].set_title("(a) Gaussian noise σ = 5"); axs[1].set_title("(b) H.264 re-encoding")
    for ax in axs:
        ax.set_xlabel("PSNR-Y of stego video (dB)"); ax.set_ylabel("BER (%)"); ax.grid(alpha=0.3)
        ax.invert_xaxis()
    axs[0].legend(frameon=False)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=COL["dct3"], lw=1.5), Line2D([], [], color=COL["dc"], lw=1.5),
          Line2D([], [], color="k", lw=1, ls="-"), Line2D([], [], color="k", lw=1, ls="--"),
          Line2D([], [], color="k", lw=1, ls=":")]
    axs[1].legend(hs, ["3D-AC", "3D-DC", "CRF 18", "CRF 23", "CRF 28"], frameon=False, fontsize=6.5,
                  loc="lower left", ncol=1, handlelength=1.8)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_tradeoff.png")


# 7 ------------------------------------------------------------- per-frame PSNR
def perframe():
    fig, ax = plt.subplots(figsize=(W1, 1.95))
    for m in ["dct2", "dct3", "dc"]:
        P = []
        for s in SEQS:
            Y, U, V, _ = load(s)
            S = emb(m, Y)
            P.append([10 * np.log10(255 ** 2 / max(1e-9, np.mean((Y[k].astype(float) - S[k]) ** 2)))
                      for k in range(len(Y))])
        P = np.array(P)
        mu = P.mean(0)
        ax.plot(np.arange(1, len(mu) + 1), mu, lw=1.2, color=COL[m], label=SHORT[m])
        ax.fill_between(np.arange(1, len(mu) + 1), P.min(0), P.max(0), color=COL[m], alpha=0.12, lw=0)
    ax.set_xlabel("frame"); ax.set_ylabel("PSNR-Y (dB)"); ax.grid(alpha=0.3)
    ax.set_ylim(51.5, 63); ax.legend(ncol=3, fontsize=7, frameon=False, loc="lower center")
    save(fig, "fig_perframe.png")


# 8 ------------------------------------------------------------- rounding margin
def _deviation(m, Y, S):
    """Signed deviation of each used carrier from its target QIM lattice after integer rounding/clipping."""
    coded = core.encode(BITS, R)
    if m == "dct2":
        P = np.array(core.POS2)
        Bk, _ = core._blocks(core._crop(S, 1).astype(np.float64))
        fl = dctn(Bk, axes=(3, 4), norm="ortho").reshape(-1, 8, 8)
        order = core._order(fl.shape[0] * 4, KEY)[: len(coded)]
        x = fl[order // 4, P[order % 4, 0], P[order % 4, 1]]
    else:
        P = np.array(core.POS3["proposed" if m == "dct3" else "static"])
        C, _ = core._cubes(core._crop(S).astype(np.float64))
        fl = dctn(C, axes=(3, 4, 5), norm="ortho").reshape(-1, 8, 8, 8)
        order = core._order(fl.shape[0] * 4, KEY)[: len(coded)]
        q = order % 4
        x = fl[order // 4, P[q, 0], P[q, 1], P[q, 2]]
    off = coded * DELTA / 2
    return x - (DELTA * np.round((x - off) / DELTA) + off)


def margin():
    stats, hist = {}, {}
    for s in SEQS:
        Y, U, V, _ = load(s)
        stats[s] = {}
        for m in ["dct2", "dct3", "dc"]:
            S = emb(m, Y)
            e = _deviation(m, Y, S)
            # per-pixel amplitude of the embedding change before rounding (how much survives integer rounding)
            stats[s][m] = dict(std=float(e.std()), frac_gt3=float(np.mean(np.abs(e) > DELTA / 8)),
                               frac_px_changed=float(np.mean(S != Y)))
            if s == "foreman":
                hist[m] = e
    json.dump(stats, open(os.path.join(OUT, "margin.json"), "w"), indent=1)
    fig, ax = plt.subplots(figsize=(W1, 1.95))
    bins = np.linspace(-6, 6, 61)
    for m in ["dct2", "dct3", "dc"]:
        ax.hist(hist[m], bins=bins, histtype="step", lw=1.3, color=COL[m],
                label=f"{SHORT[m]} (std {hist[m].std():.2f})", density=True)
    ax.set_yscale("log"); ax.set_xlabel("carrier deviation from target lattice point")
    ax.set_ylabel("density (log)"); ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=0.8, handlelength=1.2)
    ax.axvline(-DELTA / 4, color="#999", ls=":", lw=0.8); ax.axvline(DELTA / 4, color="#999", ls=":", lw=0.8)
    save(fig, "fig_margin.png")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["framework", "dataset", "basis", "visual", "xt_slice", "attacks", "temporal_per_seq",
                            "detect", "tradeoff", "perframe", "margin"]
    for name in todo:
        globals()[name](); print("ok", name, flush=True)
