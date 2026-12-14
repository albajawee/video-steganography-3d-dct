"""
Video Steganography in the 3D-DCT domain (spatio-temporal cube).

Idea: a video is a 3D volume V(x, y, t). We split it into 8x8x8 cubes,
apply a 3D-DCT to each cube, and hide message bits in selected
mid-frequency *spatio-temporal* coefficients using QIM
(Quantization Index Modulation). Extraction is BLIND: only the stego
video + the secret key are needed, not the original video.

Two carrier sets are available (see the paper):
  "ac"  temporal-AC carriers (w >= 1): exact decoding at the default strength
  "dc"  temporal-DC carriers (w = 0) : ~80 % less flicker, far more robust to frame blending
        (default step 32 instead of 24, needed for exact decoding in colour video)
Key-dithered QIM (default on) shifts every quantiser by a secret offset so that the
coefficients do not reveal the QIM lattice to an observer without the key.

Usage:
  python stego3d.py demo
  python stego3d.py hide    cover.avi stego.avi "secret message" --key 1234 [--carriers dc] [--no-dither]
  python stego3d.py extract stego.avi --key 1234 [--carriers dc] [--no-dither]
"""
import argparse
import sys

import cv2
import numpy as np
from scipy.fft import dctn, idctn

B = 8                     # cube size: 8 x 8 pixels x 8 frames
DELTA = 24.0              # QIM step: bigger = more robust, smaller = more invisible
REPEAT = 3                # each bit is written 3 times (majority vote)
HEADER_BITS = 32          # message length (in bytes) stored first
# (t, y, x) positions inside the 8x8x8 DCT cube used to carry bits
CARRIERS = {
    "ac": [(1, 1, 2), (1, 2, 1), (2, 1, 1), (2, 2, 2)],   # temporal-AC: the pattern changes inside the cube
    "dc": [(0, 1, 2), (0, 2, 1), (0, 1, 1), (0, 2, 2)],   # temporal-DC: the pattern is constant over 8 frames
}
POSITIONS = CARRIERS["ac"]  # kept for backward compatibility
# default QIM step per carrier set: temporal-DC carriers lose more margin to integer rounding and to the
# BGR <-> YCrCb round trip, so they need a slightly larger step for exact decoding in colour video
DEFAULT_DELTA = {"ac": 24.0, "dc": 32.0}


# ---------------------------------------------------------------- video I/O
def write_video(path, frames, fps=20):
    """Lossless AVI (FFV1) so not a single bit is lost when saving."""
    t, h, w, _ = frames.shape
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError("FFV1 codec not available in this OpenCV build")
    for f in frames:
        vw.write(f)
    vw.release()


def read_video(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise RuntimeError(f"could not read video: {path}")
    return np.stack(frames)


def make_cover_video(path, n=64, h=240, w=320):
    """A colourful animated scene (moving balls over a moving gradient)."""
    yy, xx = np.mgrid[0:h, 0:w]
    frames = []
    for i in range(n):
        ph = i / n * 2 * np.pi
        img = np.zeros((h, w, 3), np.float32)
        img[..., 0] = 120 + 80 * np.sin(xx / 60 + ph)
        img[..., 1] = 110 + 70 * np.sin(yy / 45 - ph)
        img[..., 2] = 130 + 60 * np.cos((xx + yy) / 80 + ph)
        img = np.clip(img, 0, 255).astype(np.uint8)
        for k, col in enumerate([(40, 200, 255), (255, 90, 60), (90, 255, 120)]):
            cx = int(w / 2 + (w / 3) * np.cos(ph * (k + 1) + k))
            cy = int(h / 2 + (h / 3) * np.sin(ph * (k + 1) * 0.8 + k))
            cv2.circle(img, (cx, cy), 22 + 6 * k, col, -1, cv2.LINE_AA)
        cv2.putText(img, f"frame {i:02d}", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        frames.append(img)
    frames = np.stack(frames)
    if path:
        write_video(path, frames)
    return frames


# ---------------------------------------------------------- bits <-> text
def text_to_bits(msg):
    data = msg.encode("utf-8")
    header = [(len(data) >> (HEADER_BITS - 1 - i)) & 1 for i in range(HEADER_BITS)]
    body = np.unpackbits(np.frombuffer(data, np.uint8)).tolist()
    return np.array(header + body, np.uint8)


def bits_to_text(bits):
    n = 0
    for b in bits[:HEADER_BITS]:
        n = (n << 1) | int(b)
    body = bits[HEADER_BITS:HEADER_BITS + 8 * n]
    data = np.packbits(body[: len(body) // 8 * 8]).tobytes()
    return data.decode("utf-8", errors="replace"), n


# ------------------------------------------------------------- the core
def _delta(delta, carriers):
    return DEFAULT_DELTA[carriers] if delta is None else float(delta)


def _positions(carriers):
    if carriers not in CARRIERS:
        raise ValueError(f"carriers must be one of {list(CARRIERS)}")
    return np.array(CARRIERS[carriers])


def _slots(shape, key, n_pos=4):
    """All (cube, position) carriers, shuffled by the secret key."""
    t, h, w = shape
    nt, nh, nw = t // B, h // B, w // B
    total = nt * nh * nw * n_pos
    order = np.random.default_rng(key).permutation(total)
    return order, (nt, nh, nw)


def _dither(total, key, delta):
    """Secret offset in [0, delta) for every slot (key-dithered QIM)."""
    return np.random.default_rng([key, 77]).uniform(0, delta, total)


def _cubes(Y, grid):
    nt, nh, nw = grid
    c = Y[: nt * B, : nh * B, : nw * B].reshape(nt, B, nh, B, nw, B)
    return c.transpose(0, 2, 4, 1, 3, 5)          # (nt,nh,nw,8,8,8)


def _uncubes(cubes, Y, grid):
    nt, nh, nw = grid
    out = Y.copy()
    out[: nt * B, : nh * B, : nw * B] = (
        cubes.transpose(0, 3, 1, 4, 2, 5).reshape(nt * B, nh * B, nw * B))
    return out


def _qim(c, bits, delta):
    off = bits * delta / 2.0
    return delta * np.round((c - off) / delta) + off


def _qim_read(c, delta):
    d0 = np.abs(c - delta * np.round(c / delta))
    d1 = np.abs(c - (delta * np.round((c - delta / 2) / delta) + delta / 2))
    return (d1 < d0).astype(np.uint8)


def capacity_bytes(shape, repeat=REPEAT):
    t, h, w = shape[:3]
    slots = (t // B) * (h // B) * (w // B) * 4
    return max(0, (slots // repeat - HEADER_BITS) // 8)


def _luma(frames):
    return cv2.cvtColor(frames.reshape(-1, frames.shape[2], 3),
                        cv2.COLOR_BGR2YCrCb).reshape(frames.shape).astype(np.float64)


def hide(frames, msg, key, delta=None, repeat=REPEAT, carriers="ac", dither=True):
    """Hide a UTF-8 message in the luminance of BGR frames (T, H, W, 3). Returns stego frames.
    delta=None uses DEFAULT_DELTA for the chosen carrier set."""
    P = _positions(carriers)
    delta = _delta(delta, carriers)
    ycc = _luma(frames)
    Y = ycc[..., 0]
    order, grid = _slots(Y.shape, key, len(P))
    bits = np.repeat(text_to_bits(msg), repeat)
    if len(bits) > len(order):
        raise ValueError(f"message too long; capacity is {capacity_bytes(frames.shape, repeat)} bytes")

    D = dctn(_cubes(Y, grid), axes=(3, 4, 5), norm="ortho")   # 3D-DCT of every cube
    flat = D.reshape(-1, B, B, B)
    sel = order[: len(bits)]
    cube, p = sel // len(P), sel % len(P)
    d = _dither(len(order), key, delta)[sel] if dither else 0.0
    w, v, u = P[p, 0], P[p, 1], P[p, 2]
    flat[cube, w, v, u] = _qim(flat[cube, w, v, u] - d, bits, delta) + d
    ycc[..., 0] = _uncubes(idctn(D, axes=(3, 4, 5), norm="ortho"), Y, grid)
    ycc = np.clip(np.round(ycc), 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc.reshape(-1, frames.shape[2], 3),
                        cv2.COLOR_YCrCb2BGR).reshape(frames.shape)


def extract_bits(frames, key, nbits=None, delta=None, repeat=REPEAT, carriers="ac", dither=True):
    """Blind extraction of nbits message bits. Returns (decoded bits, raw coded bits)."""
    P = _positions(carriers)
    delta = _delta(delta, carriers)
    Y = _luma(frames)[..., 0]
    order, grid = _slots(Y.shape, key, len(P))
    flat = dctn(_cubes(Y, grid), axes=(3, 4, 5), norm="ortho").reshape(-1, B, B, B)
    n = len(order) // repeat if nbits is None else nbits
    sel = order[: n * repeat]
    cube, p = sel // len(P), sel % len(P)
    d = _dither(len(order), key, delta)[sel] if dither else 0.0
    raw = _qim_read(flat[cube, P[p, 0], P[p, 1], P[p, 2]] - d, delta)
    return (raw.reshape(-1, repeat).sum(1) > repeat // 2).astype(np.uint8), raw


def extract(frames, key, delta=None, repeat=REPEAT, carriers="ac", dither=True):
    """Read the header first, then exactly the needed bits, and decode the UTF-8 message."""
    kw = dict(delta=delta, repeat=repeat, carriers=carriers, dither=dither)
    hdr, _ = extract_bits(frames, key, HEADER_BITS, **kw)
    n = int("".join(map(str, hdr)), 2)
    n = min(n, capacity_bytes(frames.shape, repeat))
    bits, _ = extract_bits(frames, key, HEADER_BITS + 8 * n, **kw)
    return bits_to_text(bits)[0]


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description="3D-DCT video steganography")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--key", type=int, default=1234, help="secret key (integer)")
        p.add_argument("--delta", type=float, default=None, help="QIM step (default: 24 for ac, 32 for dc)")
        p.add_argument("--repeat", type=int, default=REPEAT, help="repetitions per bit (odd)")
        p.add_argument("--carriers", choices=list(CARRIERS), default="ac", help="carrier set")
        p.add_argument("--no-dither", action="store_true", help="use plain (undithered) QIM")

    h = sub.add_parser("hide"); h.add_argument("cover"); h.add_argument("out"); h.add_argument("message")
    common(h)
    e = sub.add_parser("extract"); e.add_argument("stego")
    common(e)
    sub.add_parser("demo")
    a = ap.parse_args()

    if a.cmd == "hide":
        cover = read_video(a.cover)
        stego = hide(cover, a.message, a.key, a.delta, a.repeat, a.carriers, not a.no_dither)
        write_video(a.out, stego)
        print(f"hidden {len(a.message.encode())} bytes | PSNR = {psnr(cover, stego):.2f} dB")
    elif a.cmd == "extract":
        print(extract(read_video(a.stego), a.key, a.delta, a.repeat, a.carriers, not a.no_dither))
    else:
        import demo
        demo.run()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
