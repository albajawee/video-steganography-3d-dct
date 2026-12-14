"""
Full benchmark of the temporal-DC carrier configuration (pos="static", w = 0) of the 3D-DCT scheme,
so that it can be reported next to the temporal-AC configuration (pos="proposed").
Run after run_extra2.py:  python bench/run_extra3.py      -> bench.json["dc"]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import core
import vio
from run_bench import OUT, SEQS, KEY, R, DELTA, NBITS, psnr, ssim, trv, ber, load, log
from run_extra import lattice_stat

POS = "static"


def main():
    path = os.path.join(OUT, "bench.json")
    J = json.load(open(path))
    bits = np.random.default_rng(1).integers(0, 2, NBITS).astype(np.uint8)
    videos = {s: load(s) for s in SEQS}
    emb = lambda Y, b=bits, d=DELTA, r=R, dith=False: core.embed3(Y, b, KEY, d, r, POS, dither=dith)
    ext = lambda A, n=NBITS, d=DELTA, r=R, dith=False: core.extract3(A, n, KEY, d, r, POS, dither=dith)
    DC = {}

    # E1 equal payload
    e1 = {}
    for s, (Y, U, V, fps) in videos.items():
        t0 = time.perf_counter(); S = emb(Y); te = time.perf_counter() - t0
        t0 = time.perf_counter(); dec, _ = ext(S); tx = time.perf_counter() - t0
        e1[s] = dict(psnr=psnr(Y, S), ssim=ssim(Y, S), trv=trv(Y, S),
                     maxdiff=int(np.abs(Y.astype(int) - S.astype(int)).max()), ber=ber(dec, bits),
                     t_embed=te, t_extract=tx)
    log("DC E1", {s: round(v["psnr"], 2) for s, v in e1.items()})
    DC["e1"] = e1

    # E1b full capacity
    e1b = {}
    for s, (Y, U, V, fps) in videos.items():
        nb = core.capacity_bits(Y.shape, "dct3", R)
        full = np.random.default_rng(5).integers(0, 2, nb).astype(np.uint8)
        S = emb(Y, full)
        e1b[s] = dict(psnr=psnr(Y, S), ssim=ssim(Y, S), ber=ber(ext(S, nb)[0], full))
    log("DC E1b", {s: round(v["psnr"], 2) for s, v in e1b.items()})
    DC["e1b"] = e1b

    # E2 + E6 attacks
    attacks = {
        "none": lambda Y, U, V, f: Y,
        "gauss_s2": lambda Y, U, V, f: vio.gaussian_noise(Y, 2),
        "gauss_s5": lambda Y, U, V, f: vio.gaussian_noise(Y, 5),
        "saltpepper_1pct": lambda Y, U, V, f: vio.salt_pepper(Y, 0.01),
        "brightness_+20": lambda Y, U, V, f: vio.brightness(Y, 20),
        "mean_3x3": lambda Y, U, V, f: vio.blur3(Y),
        "median_3x3": lambda Y, U, V, f: vio.median3(Y),
        "tmean2": lambda Y, U, V, f: vio.temporal_mean(Y, 2),
        "tmean3": lambda Y, U, V, f: vio.temporal_mean(Y, 3),
        "h264_crf18": lambda Y, U, V, f: vio.reencode(Y, U, V, f, "libx264", 18)[0],
        "h264_crf23": lambda Y, U, V, f: vio.reencode(Y, U, V, f, "libx264", 23)[0],
        "h264_crf28": lambda Y, U, V, f: vio.reencode(Y, U, V, f, "libx264", 28)[0],
        "h265_crf23": lambda Y, U, V, f: vio.reencode(Y, U, V, f, "libx265", 23)[0],
    }
    e2 = {}
    for s, (Y, U, V, fps) in videos.items():
        S = emb(Y)
        e2[s] = {}
        for an, fn in attacks.items():
            dec, raw = ext(fn(S, U, V, fps))
            e2[s][an] = dict(ber=ber(dec, bits), ber_raw=ber(raw, core.encode(bits, R)))
        log("DC E2", s, {a: round(v["ber"], 1) for a, v in e2[s].items()})
    DC["e2"] = e2

    # E3 strength sweep
    e3 = {}
    for d in [16, 24, 32, 48, 64, 96]:
        row = {"psnr": [], "ssim": [], "ber_clean": [], "ber_s5": [], "ber_crf18": [], "ber_crf23": [], "ber_crf28": []}
        for s, (Y, U, V, fps) in videos.items():
            S = emb(Y, d=d)
            row["psnr"].append(psnr(Y, S)); row["ssim"].append(ssim(Y, S))
            for k, A in [("ber_clean", S), ("ber_s5", vio.gaussian_noise(S, 5)),
                         ("ber_crf18", vio.reencode(S, U, V, fps, "libx264", 18)[0]),
                         ("ber_crf23", vio.reencode(S, U, V, fps, "libx264", 23)[0]),
                         ("ber_crf28", vio.reencode(S, U, V, fps, "libx264", 28)[0])]:
                row[k].append(ber(ext(A, d=d)[0], bits))
        e3[str(d)] = {k: float(np.mean(v)) for k, v in row.items()}
        log("DC E3", d, {k: round(v, 2) for k, v in e3[str(d)].items()})
    DC["e3"] = e3

    # E7 robust profile
    nb = 1024
    b7 = bits[:nb]
    e7 = {}
    for r in [3, 5, 7, 9]:
        row = {"psnr": [], "ssim": [], "ber_crf18": [], "ber_crf23": [], "ber_h265_crf23": [],
               "exact_crf18": 0, "exact_crf23": 0}
        for s, (Y, U, V, fps) in videos.items():
            S = emb(Y, b7, 96.0, r)
            f = lambda A: ber(ext(A, nb, 96.0, r)[0], b7)
            row["psnr"].append(psnr(Y, S)); row["ssim"].append(ssim(Y, S))
            b18 = f(vio.reencode(S, U, V, fps, "libx264", 18)[0])
            b23 = f(vio.reencode(S, U, V, fps, "libx264", 23)[0])
            b5 = f(vio.reencode(S, U, V, fps, "libx265", 23)[0])
            row["ber_crf18"].append(b18); row["ber_crf23"].append(b23); row["ber_h265_crf23"].append(b5)
            row["exact_crf18"] += int(b18 == 0); row["exact_crf23"] += int(b23 == 0)
        e7[f"r{r}"] = {k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in row.items()}
        e7[f"r{r}"]["per_seq_crf18"] = row["ber_crf18"]
        log("DC E7", r, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in e7[f"r{r}"].items() if k != "per_seq_crf18"})
    DC["e7"] = e7

    # E8 detectability + E9 dither robustness
    e8 = {}
    for s, (Y, U, V, fps) in videos.items():
        nbf = core.capacity_bits(Y.shape, "dct3", R)
        full = np.random.default_rng(5).integers(0, 2, nbf).astype(np.uint8)
        S0, S1 = emb(Y, full), emb(Y, full, dith=True)
        e8[s] = dict(cover=lattice_stat(core.carrier_coeffs(Y, POS), DELTA),
                     qim=lattice_stat(core.carrier_coeffs(S0, POS), DELTA),
                     dithered=lattice_stat(core.carrier_coeffs(S1, POS), DELTA),
                     psnr_dithered=psnr(Y, S1), ber_dithered=ber(ext(S1, nbf, dith=True)[0], full))
    log("DC E8", {s: (round(v["cover"], 3), round(v["qim"], 3), round(v["dithered"], 3)) for s, v in e8.items()})
    DC["e8"] = e8

    e9 = {}
    for name, dith in [("plain", False), ("dithered", True)]:
        row = {"clean": [], "s2": [], "s5": [], "tmean3": [], "median3": [], "crf18": []}
        for s, (Y, U, V, fps) in videos.items():
            S = emb(Y, dith=dith)
            g = lambda A: ber(ext(A, dith=dith)[0], bits)
            row["clean"].append(g(S)); row["s2"].append(g(vio.gaussian_noise(S, 2)))
            row["s5"].append(g(vio.gaussian_noise(S, 5))); row["tmean3"].append(g(vio.temporal_mean(S, 3)))
            row["median3"].append(g(vio.median3(S)))
            row["crf18"].append(g(vio.reencode(S, U, V, fps, "libx264", 18)[0]))
        e9[name] = {k: float(np.mean(v)) for k, v in row.items()}
        log("DC E9", name, {k: round(v, 2) for k, v in e9[name].items()})
    DC["e9"] = e9

    J = json.load(open(path))  # re-read in case of concurrent edits
    J["dc"] = DC
    with open(path, "w") as f:
        json.dump(J, f, indent=1)
    log("saved dc")


if __name__ == "__main__":
    main()
