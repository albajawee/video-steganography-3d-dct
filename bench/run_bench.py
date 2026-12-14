"""
Full benchmark for the paper.  Run from the repository root:  python bench/run_bench.py
Writes bench/results/bench.json (all numbers used in the paper).
"""
import json
import os
import sys
import time

import numpy as np
from skimage.metrics import structural_similarity

sys.path.insert(0, os.path.dirname(__file__))
import core
import vio

HERE = os.path.dirname(os.path.abspath(__file__))
# test sequences: <repo>/dataset/*.y4m (python scripts/download_dataset.py), or set STEGO_DATASET
DATA = os.environ.get("STEGO_DATASET", os.path.join(os.path.dirname(HERE), "dataset"))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

SEQS = ["akiyo", "news", "hall_monitor", "container", "foreman", "coastguard", "bus", "mobile"]
FRAMES = 64
KEY = 2026
R = 3
DELTA = 24.0
NBITS = 4096                       # 512-byte payload for equal-payload comparisons
METHODS = ["lsb", "dct2", "dct3"]


def log(*a):
    print(*a, flush=True)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim(a, b):
    return float(np.mean([structural_similarity(a[i], b[i], data_range=255) for i in range(len(a))]))


def trv(cover, stego):
    """Temporal residual variation: mean |r_t - r_{t-1}| of the embedding residual r = stego - cover."""
    r = stego.astype(np.float64) - cover.astype(np.float64)
    return float(np.mean(np.abs(np.diff(r, axis=0))))


def ber(a, b):
    return float(100.0 * np.mean(a != b))


def load(name):
    Y, U, V, fps = vio.read_y4m(os.path.join(DATA, f"{name}_cif.y4m"), FRAMES)
    return Y, U, V, fps


def main():
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, NBITS).astype(np.uint8)
    R_ = {"config": dict(frames=FRAMES, key=KEY, r=R, delta=DELTA, nbits=NBITS, seqs=SEQS,
                         resolution="352x288 (CIF), Y plane of YUV 4:2:0")}

    videos = {s: load(s) for s in SEQS}
    log("loaded", {s: v[0].shape for s, v in videos.items()})

    # ---------------------------------------------------------- E1 imperceptibility + runtime
    e1 = {}
    for s, (Y, U, V, fps) in videos.items():
        e1[s] = {}
        for m in METHODS:
            t0 = time.perf_counter(); S = core.embed(m, Y, bits, KEY, DELTA, R); te = time.perf_counter() - t0
            t0 = time.perf_counter(); dec, _ = core.extract(m, S, NBITS, KEY, DELTA, R); tx = time.perf_counter() - t0
            e1[s][m] = dict(psnr=psnr(Y, S), ssim=ssim(Y, S), trv=trv(Y, S),
                            maxdiff=int(np.abs(Y.astype(int) - S.astype(int)).max()),
                            ber=ber(dec, bits), t_embed=te, t_extract=tx)
        log("E1", s, {m: round(e1[s][m]["psnr"], 2) for m in METHODS})
    R_["e1_equal_payload"] = e1

    # ---------------------------------------------------------- E1b capacity / full payload (proposed)
    e1b = {}
    for s, (Y, U, V, fps) in videos.items():
        nb = core.capacity_bits(Y.shape, "dct3", R)
        full = rng.integers(0, 2, nb).astype(np.uint8)
        S = core.embed("dct3", Y, full, KEY, DELTA, R)
        dec, _ = core.extract("dct3", S, nb, KEY, DELTA, R)
        e1b[s] = dict(bits=nb, bytes=nb // 8, bpp=nb / Y.size, psnr=psnr(Y, S), ssim=ssim(Y, S),
                      ber=ber(dec, full))
        log("E1b", s, e1b[s])
    R_["e1b_full_capacity"] = e1b
    R_["capacity_bits"] = {m: core.capacity_bits(videos["foreman"][0].shape, m, R) for m in METHODS}

    # ---------------------------------------------------------- E2 attacks
    attacks = {
        "none": lambda Y, U, V, f: Y,
        "gauss_s2": lambda Y, U, V, f: vio.gaussian_noise(Y, 2),
        "gauss_s5": lambda Y, U, V, f: vio.gaussian_noise(Y, 5),
        "saltpepper_1pct": lambda Y, U, V, f: vio.salt_pepper(Y, 0.01),
        "brightness_+20": lambda Y, U, V, f: vio.brightness(Y, 20),
        "mean_3x3": lambda Y, U, V, f: vio.blur3(Y),
        "median_3x3": lambda Y, U, V, f: vio.median3(Y),
        "h264_crf18": lambda Y, U, V, f: vio.reencode(Y, U, V, f, "libx264", 18)[0],
        "h264_crf23": lambda Y, U, V, f: vio.reencode(Y, U, V, f, "libx264", 23)[0],
        "h264_crf28": lambda Y, U, V, f: vio.reencode(Y, U, V, f, "libx264", 28)[0],
        "h265_crf23": lambda Y, U, V, f: vio.reencode(Y, U, V, f, "libx265", 23)[0],
    }
    e2 = {}
    for s, (Y, U, V, fps) in videos.items():
        e2[s] = {}
        for m in METHODS:
            S = core.embed(m, Y, bits, KEY, DELTA, R)
            e2[s][m] = {}
            for an, fn in attacks.items():
                A = fn(S, U, V, fps)
                dec, raw = core.extract(m, A, NBITS, KEY, DELTA, R)
                e2[s][m][an] = dict(ber=ber(dec, bits), ber_raw=ber(raw, core.encode(bits, R)))
        log("E2", s, {m: {a: round(v["ber"], 1) for a, v in e2[s][m].items()} for m in METHODS})
    R_["e2_attacks"] = e2

    # H.264 bitrates of the covers (context)
    R_["h264_kbps"] = {s: {crf: vio.reencode(*videos[s], "libx264", crf)[1] for crf in (18, 23, 28)}
                       for s in SEQS}

    # ---------------------------------------------------------- E3 strength sweep (proposed vs low-freq set)
    e3 = {}
    for pos in ["proposed", "lowfreq"]:
        e3[pos] = {}
        for d in [16, 24, 32, 48, 64, 96]:
            row = {"psnr": [], "ssim": [], "ber_clean": [], "ber_s5": [], "ber_crf18": [], "ber_crf23": [], "ber_crf28": []}
            for s, (Y, U, V, fps) in videos.items():
                S = core.embed3(Y, bits, KEY, d, R, pos)
                row["psnr"].append(psnr(Y, S)); row["ssim"].append(ssim(Y, S))
                for key_, A in [("ber_clean", S), ("ber_s5", vio.gaussian_noise(S, 5)),
                                ("ber_crf18", vio.reencode(S, U, V, fps, "libx264", 18)[0]),
                                ("ber_crf23", vio.reencode(S, U, V, fps, "libx264", 23)[0]),
                                ("ber_crf28", vio.reencode(S, U, V, fps, "libx264", 28)[0])]:
                    row[key_].append(ber(core.extract3(A, NBITS, KEY, d, R, pos)[0], bits))
            e3[pos][d] = {k: float(np.mean(v)) for k, v in row.items()}
            log("E3", pos, d, {k: round(v, 2) for k, v in e3[pos][d].items()})
    R_["e3_delta_sweep"] = e3

    # ---------------------------------------------------------- E4 coefficient-set ablation (delta 24)
    e4 = {}
    for pos in core.POS3:
        row = {"psnr": [], "ssim": [], "trv": [], "ber_s5": [], "ber_crf23": [], "ber_mean3": []}
        for s, (Y, U, V, fps) in videos.items():
            S = core.embed3(Y, bits, KEY, DELTA, R, pos)
            row["psnr"].append(psnr(Y, S)); row["ssim"].append(ssim(Y, S)); row["trv"].append(trv(Y, S))
            row["ber_s5"].append(ber(core.extract3(vio.gaussian_noise(S, 5), NBITS, KEY, DELTA, R, pos)[0], bits))
            row["ber_crf23"].append(ber(core.extract3(vio.reencode(S, U, V, fps, "libx264", 23)[0], NBITS, KEY, DELTA, R, pos)[0], bits))
            row["ber_mean3"].append(ber(core.extract3(vio.blur3(S), NBITS, KEY, DELTA, R, pos)[0], bits))
        e4[pos] = {k: float(np.mean(v)) for k, v in row.items()}
        log("E4", pos, {k: round(v, 3) for k, v in e4[pos].items()})
    R_["e4_ablation"] = e4

    # ---------------------------------------------------------- E5 key security
    Y = videos["foreman"][0]
    S = core.embed("dct3", Y, bits, KEY, DELTA, R)
    wrong = [int(k) for k in np.random.default_rng(9).integers(0, 2**31 - 1, 200) if k != KEY]
    wb = [ber(core.extract3(S, NBITS, k, DELTA, R)[0], bits) for k in wrong]
    R_["e5_keys"] = dict(n=len(wrong), ber_mean=float(np.mean(wb)), ber_min=float(np.min(wb)),
                         ber_max=float(np.max(wb)),
                         key_plus1=ber(core.extract3(S, NBITS, KEY + 1, DELTA, R)[0], bits),
                         correct=ber(core.extract3(S, NBITS, KEY, DELTA, R)[0], bits))
    log("E5", R_["e5_keys"])

    with open(os.path.join(OUT, "bench.json"), "w") as f:
        json.dump(R_, f, indent=1)
    log("saved", os.path.join(OUT, "bench.json"))


if __name__ == "__main__":
    main()
