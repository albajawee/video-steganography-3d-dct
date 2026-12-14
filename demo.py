"""Full demo: cover video -> hide -> extract -> figures for the presentation."""
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dctn

import stego3d as s

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MSG = "مرحبا يا دكتور! This message is hidden inside the video cube."
KEY = 1234


def rgb(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def fig_cube(frames, path):
    """The video as a 3D volume: frames stacked along the time axis."""
    fig = plt.figure(figsize=(9, 6), dpi=130)
    ax = fig.add_subplot(projection="3d")
    step = 4
    for t in range(0, 64, 9):
        img = rgb(frames[t])[::step, ::step] / 255.0
        h, w = img.shape[:2]
        X, Z = np.meshgrid(np.arange(w), np.arange(h)[::-1])
        Y = np.full_like(X, t, dtype=float)
        ax.plot_surface(X, Y, Z, facecolors=img, rstride=1, cstride=1,
                        shade=False, linewidth=0, antialiased=False, alpha=0.95)
    ax.set_xlabel("x (width)"); ax.set_ylabel("t (time / frame)"); ax.set_zlabel("y (height)")
    ax.set_title("Video = 3D volume  V(x, y, t)", fontsize=14)
    ax.view_init(elev=18, azim=-62)
    ax.set_box_aspect((1.3, 1.6, 1))
    fig.tight_layout(); fig.savefig(path, transparent=False, facecolor="white"); plt.close(fig)


def fig_dct(frames, path):
    """One 8x8x8 cube in the 3D-DCT domain, with the carrier positions."""
    Y = cv2.cvtColor(frames[:8].reshape(-1, frames.shape[2], 3),
                     cv2.COLOR_BGR2YCrCb).reshape(8, *frames.shape[1:3], 3)[..., 0]
    cube = Y[:, 96:104, 136:144].astype(float)
    D = np.log1p(np.abs(dctn(cube, norm="ortho")))
    t, y, x = np.mgrid[0:8, 0:8, 0:8]
    fig = plt.figure(figsize=(8, 6), dpi=130)
    ax = fig.add_subplot(projection="3d")
    sc = ax.scatter(x.ravel(), t.ravel(), y.ravel(), c=D.ravel(), cmap="viridis",
                    s=18 + 25 * D.ravel(), alpha=0.35)
    P = np.array(s.POSITIONS)
    ax.scatter(P[:, 2], P[:, 0], P[:, 1], c="#e4572e", s=320, marker="*",
               edgecolors="k", label="hidden bits here", depthshade=False)
    ax.set_xlabel("horizontal freq"); ax.set_ylabel("temporal freq"); ax.set_zlabel("vertical freq")
    ax.set_title("3D-DCT of one 8x8x8 cube", fontsize=14)
    ax.legend(loc="upper left")
    fig.colorbar(sc, shrink=0.6, label="log |coefficient|")
    fig.tight_layout(); fig.savefig(path, facecolor="white"); plt.close(fig)


def fig_compare(cover, stego, path, t=20):
    diff = np.abs(cover[t].astype(int) - stego[t].astype(int))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), dpi=130)
    ax[0].imshow(rgb(cover[t])); ax[0].set_title("Original (cover)", fontsize=15)
    ax[1].imshow(rgb(stego[t])); ax[1].set_title("With hidden message (stego)", fontsize=15)
    ax[2].imshow(np.clip(diff * 40, 0, 255).astype(np.uint8).max(2), cmap="magma")
    ax[2].set_title(f"Difference x40  (max = {diff.max()} / 255)", fontsize=15)
    for a in ax: a.axis("off")
    fig.tight_layout(); fig.savefig(path, facecolor="white"); plt.close(fig)


def fig_psnr(cover, stego, path):
    vals = [s.psnr(cover[i], stego[i]) for i in range(len(cover))]
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=130)
    ax.plot(vals, color="#2a6fdb", lw=2.5, label="our stego video")
    ax.axhline(40, color="#e4572e", ls="--", lw=2, label="40 dB = invisible to the eye")
    ax.set_ylim(30, 60); ax.set_xlabel("frame"); ax.set_ylabel("PSNR (dB)")
    ax.set_title("Quality of every frame after hiding", fontsize=14)
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, facecolor="white"); plt.close(fig)
    return float(np.mean(vals))


def robustness(stego, path):
    bits = s.text_to_bits(MSG)
    rng = np.random.default_rng(0)
    sigmas = [0, 1, 2, 3, 4, 5, 6]
    raw_ber, ecc_ber = [], []
    for sg in sigmas:
        noisy = np.clip(stego + rng.normal(0, sg, stego.shape), 0, 255).astype(np.uint8)
        dec, raw = s.extract_bits(noisy, KEY, len(bits))
        raw_ber.append(100 * (raw != np.repeat(bits, s.REPEAT)).mean())
        ecc_ber.append(100 * (dec != bits).mean())
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=130)
    ax.plot(sigmas, raw_ber, "o-", color="#e4572e", lw=2.5, label="without error correction")
    ax.plot(sigmas, ecc_ber, "s-", color="#2a6fdb", lw=2.5, label="with repetition x3 (majority vote)")
    ax.set_xlabel("added noise (std, pixel levels)"); ax.set_ylabel("bit error rate (%)")
    ax.set_title("Robustness against noise", fontsize=14); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, facecolor="white"); plt.close(fig)
    return list(zip(sigmas, raw_ber, ecc_ber))


def side_by_side_gif(cover, stego, path):
    from PIL import Image
    ims = []
    for i in range(0, len(cover), 2):
        a, b = rgb(cover[i]), rgb(stego[i])
        bar = np.full((a.shape[0], 8, 3), 255, np.uint8)
        ims.append(Image.fromarray(np.hstack([a, bar, b])))
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=90, loop=0)


def run():
    os.makedirs(OUT, exist_ok=True)
    print("1) creating cover video ...")
    cover = s.make_cover_video(os.path.join(OUT, "cover.avi"))
    print(f"   {cover.shape[0]} frames, {cover.shape[2]}x{cover.shape[1]}, "
          f"capacity = {s.capacity_bytes(cover.shape)} bytes")

    print("2) hiding message ...")
    stego = s.hide(cover, MSG, KEY)
    s.write_video(os.path.join(OUT, "stego.avi"), stego)
    stego = s.read_video(os.path.join(OUT, "stego.avi"))      # read back from disk

    print("3) extracting WITHOUT the original video ...")
    print("   correct key ->", s.extract(stego, KEY))
    wrong = s.extract(stego, 9999)
    print("   wrong key   ->", "".join(c if c.isprintable() else "·" for c in wrong[:40]))

    print("4) figures ...")
    fig_cube(cover, os.path.join(OUT, "fig_cube.png"))
    fig_dct(cover, os.path.join(OUT, "fig_dct.png"))
    fig_compare(cover, stego, os.path.join(OUT, "fig_compare.png"))
    mean_psnr = fig_psnr(cover, stego, os.path.join(OUT, "fig_psnr.png"))
    rob = robustness(stego, os.path.join(OUT, "fig_robust.png"))
    side_by_side_gif(cover, stego, os.path.join(OUT, "side_by_side.gif"))

    print(f"\nPSNR (whole video) = {s.psnr(cover, stego):.2f} dB   mean per frame = {mean_psnr:.2f} dB")
    print(f"max pixel change   = {np.abs(cover.astype(int) - stego.astype(int)).max()} / 255")
    print("noise std | BER raw % | BER with ECC %")
    for sg, r, e in rob:
        print(f"   {sg:>3}    |  {r:6.2f}   |  {e:6.2f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run()
