"""
Additional experiments (run after run_bench.py):  python bench/run_extra.py
  E6  temporal attacks (frame blending) - equal payload, all methods
  E7  compression-robust profile: large step + stronger repetition under H.264 / H.265
  E8  detectability of QIM lattice traces, plain vs key-dithered QIM
Results are merged into bench/results/bench.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import core
import vio
from run_bench import (DATA, OUT, SEQS, FRAMES, KEY, R, DELTA, NBITS, METHODS,
                       psnr, ssim, ber, load, log)


def lattice_stat(c, delta):
    """|E exp(2*pi*i*c/(delta/2))|: periodicity of coefficients with the union QIM lattice (spacing delta/2)."""
    return float(np.abs(np.mean(np.exp(2j * np.pi * c / (delta / 2)))))


def main():
    path = os.path.join(OUT, "bench.json")
    J = json.load(open(path))
    bits = np.random.default_rng(1).integers(0, 2, NBITS).astype(np.uint8)
    videos = {s: load(s) for s in SEQS}

    # ------------------------------------------------------------ E6 temporal attacks
    e6 = {}
    for s, (Y, U, V, fps) in videos.items():
        e6[s] = {}
        for m in METHODS:
            S = core.embed(m, Y, bits, KEY, DELTA, R)
            e6[s][m] = {}
            for an, A in [("tmean2", vio.temporal_mean(S, 2)), ("tmean3", vio.temporal_mean(S, 3))]:
                dec, raw = core.extract(m, A, NBITS, KEY, DELTA, R)
                e6[s][m][an] = dict(ber=ber(dec, bits), ber_raw=ber(raw, core.encode(bits, R)))
        log("E6", s, {m: {a: round(v["ber"], 2) for a, v in e6[s][m].items()} for m in METHODS})
    J["e6_temporal"] = e6

    # ------------------------------------------------------------ E7 robust profile (Δ=96)
    e7 = {}
    configs = [("dct3", "proposed"), ("dct3", "lowfreq"), ("dct2", None)]
    nb = 1024  # 128-byte message
    bits7 = bits[:nb]
    for m, pos in configs:
        for r in [3, 5, 7, 9]:
            name = f"{m}-{pos or '2d'}-r{r}"
            row = {"psnr": [], "ssim": [], "ber_crf18": [], "ber_crf23": [], "ber_h265_crf23": [],
                   "exact_crf18": 0, "exact_crf23": 0}
            for s, (Y, U, V, fps) in videos.items():
                if m == "dct3":
                    S = core.embed3(Y, bits7, KEY, 96.0, r, pos)
                    ext = lambda A: core.extract3(A, nb, KEY, 96.0, r, pos)[0]
                else:
                    S = core.embed2(Y, bits7, KEY, 96.0, r)
                    ext = lambda A: core.extract2(A, nb, KEY, 96.0, r)[0]
                row["psnr"].append(psnr(Y, S)); row["ssim"].append(ssim(Y, S))
                b18 = ber(ext(vio.reencode(S, U, V, fps, "libx264", 18)[0]), bits7)
                b23 = ber(ext(vio.reencode(S, U, V, fps, "libx264", 23)[0]), bits7)
                b5 = ber(ext(vio.reencode(S, U, V, fps, "libx265", 23)[0]), bits7)
                row["ber_crf18"].append(b18); row["ber_crf23"].append(b23); row["ber_h265_crf23"].append(b5)
                row["exact_crf18"] += int(b18 == 0); row["exact_crf23"] += int(b23 == 0)
            e7[name] = {k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in row.items()}
            e7[name]["per_seq_crf18"] = row["ber_crf18"]
            log("E7", name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in e7[name].items() if k != "per_seq_crf18"})
    J["e7_robust_profile"] = dict(nbits=nb, delta=96, results=e7)

    # ------------------------------------------------------------ E8 detectability, plain vs dithered QIM
    e8 = {}
    for s, (Y, U, V, fps) in videos.items():
        nbf = core.capacity_bits(Y.shape, "dct3", R)
        full = np.random.default_rng(5).integers(0, 2, nbf).astype(np.uint8)
        S0 = core.embed3(Y, full, KEY, DELTA, R)
        S1 = core.embed3(Y, full, KEY, DELTA, R, dither=True)
        e8[s] = dict(cover=lattice_stat(core.carrier_coeffs(Y), DELTA),
                     qim=lattice_stat(core.carrier_coeffs(S0), DELTA),
                     dithered=lattice_stat(core.carrier_coeffs(S1), DELTA),
                     psnr_qim=psnr(Y, S0), psnr_dithered=psnr(Y, S1),
                     ber_dithered=ber(core.extract3(S1, nbf, KEY, DELTA, R, dither=True)[0], full),
                     ber_dithered_s2=ber(core.extract3(vio.gaussian_noise(S1, 2), nbf, KEY, DELTA, R, dither=True)[0], full),
                     ber_qim_s2=ber(core.extract3(vio.gaussian_noise(S0, 2), nbf, KEY, DELTA, R)[0], full))
        log("E8", s, {k: round(v, 3) for k, v in e8[s].items()})
    J["e8_detectability"] = e8

    # histogram data for a figure (foreman)
    Y = videos["foreman"][0]
    nbf = core.capacity_bits(Y.shape, "dct3", R)
    full = np.random.default_rng(5).integers(0, 2, nbf).astype(np.uint8)
    J["e8_hist_foreman"] = {
        "cover": core.carrier_coeffs(Y).tolist(),
        "qim": core.carrier_coeffs(core.embed3(Y, full, KEY, DELTA, R)).tolist(),
        "dithered": core.carrier_coeffs(core.embed3(Y, full, KEY, DELTA, R, dither=True)).tolist(),
    }

    with open(path, "w") as f:
        json.dump(J, f, indent=1)
    log("saved extra")


if __name__ == "__main__":
    main()
