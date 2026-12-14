"""Y4M (YUV 4:2:0) reading/writing and attacks: noise, filtering, H.264 / H.265 re-encoding."""
import os
import subprocess
import tempfile

import numpy as np

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # pragma: no cover
    FFMPEG = "ffmpeg"


def read_y4m(path, max_frames=None):
    """Return Y (T,H,W) uint8, U, V (T,H/2,W/2) uint8, fps string."""
    with open(path, "rb") as f:
        header = f.readline().decode().split()
        W = int(next(t[1:] for t in header if t.startswith("W")))
        H = int(next(t[1:] for t in header if t.startswith("H")))
        fps = next((t[1:] for t in header if t.startswith("F")), "30:1")
        ysz, csz = W * H, (W // 2) * (H // 2)
        Ys, Us, Vs = [], [], []
        while max_frames is None or len(Ys) < max_frames:
            line = f.readline()
            if not line.startswith(b"FRAME"):
                break
            buf = np.frombuffer(f.read(ysz + 2 * csz), np.uint8)
            if buf.size < ysz + 2 * csz:
                break
            Ys.append(buf[:ysz].reshape(H, W))
            Us.append(buf[ysz:ysz + csz].reshape(H // 2, W // 2))
            Vs.append(buf[ysz + csz:].reshape(H // 2, W // 2))
    return np.stack(Ys), np.stack(Us), np.stack(Vs), fps


def write_y4m(path, Y, U, V, fps="30:1"):
    T, H, W = Y.shape
    with open(path, "wb") as f:
        f.write(f"YUV4MPEG2 W{W} H{H} F{fps} Ip A1:1 C420jpeg\n".encode())
        for i in range(T):
            f.write(b"FRAME\n")
            f.write(Y[i].tobytes()); f.write(U[i].tobytes()); f.write(V[i].tobytes())


def _ffmpeg(args):
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y"] + args, check=True)


def reencode(Y, U, V, fps, codec="libx264", crf=23, preset="medium"):
    """Encode with H.264/H.265 at a given CRF, decode back. Returns (Y', kbps)."""
    T, H, W = Y.shape
    with tempfile.TemporaryDirectory() as d:
        src, enc = os.path.join(d, "in.y4m"), os.path.join(d, "out.mkv")
        write_y4m(src, Y, U, V, fps)
        extra = ["-x265-params", "log-level=error"] if codec == "libx265" else []
        _ffmpeg(["-i", src, "-c:v", codec, "-preset", preset, "-crf", str(crf),
                 "-pix_fmt", "yuv420p"] + extra + [enc])
        size = os.path.getsize(enc)
        raw = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-i", enc,
                              "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                             check=True, capture_output=True).stdout
    num, den = (int(x) for x in fps.split(":"))
    secs = T / (num / den)
    per = W * H * 3 // 2
    frames = np.frombuffer(raw, np.uint8)[: T * per].reshape(T, per)
    return frames[:, : W * H].reshape(T, H, W), 8 * size / 1000 / secs


def gaussian_noise(Y, sigma, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(np.round(Y + rng.normal(0, sigma, Y.shape)), 0, 255).astype(np.uint8)


def salt_pepper(Y, p, seed=0):
    rng = np.random.default_rng(seed)
    out = Y.copy()
    m = rng.random(Y.shape)
    out[m < p / 2] = 0
    out[(m >= p / 2) & (m < p)] = 255
    return out


def brightness(Y, delta):
    return np.clip(Y.astype(int) + delta, 0, 255).astype(np.uint8)


def blur3(Y):
    from scipy.ndimage import uniform_filter
    return np.clip(np.round(uniform_filter(Y.astype(float), size=(1, 3, 3))), 0, 255).astype(np.uint8)


def temporal_mean(Y, n=3):
    """Average each frame with its temporal neighbours (frame blending)."""
    from scipy.ndimage import uniform_filter1d
    return np.clip(np.round(uniform_filter1d(Y.astype(float), size=n, axis=0, mode="nearest")), 0, 255).astype(np.uint8)


def median3(Y):
    from scipy.ndimage import median_filter
    return median_filter(Y, size=(1, 3, 3))
