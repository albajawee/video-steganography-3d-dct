"""
Follow-up experiments (run after run_extra.py):  python bench/run_extra2.py
  E4b carrier-set ablation under temporal blending and H.264 (which temporal frequency carries the robustness?)
  E9  key-dithered vs plain QIM under attacks at equal payload (does dithering cost robustness?)
Results are merged into bench/results/bench.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import core
import vio
from run_bench import OUT, SEQS, KEY, R, DELTA, NBITS, ber, load, log


def main():
    path = os.path.join(OUT, "bench.json")
    J = json.load(open(path))
    bits = np.random.default_rng(1).integers(0, 2, NBITS).astype(np.uint8)
    videos = {s: load(s) for s in SEQS}

    # ------------------------------------------------------------ E4b
    e4b = {}
    for pos in ["proposed", "static", "temporal", "lowfreq"]:
        row = {"tmean2": [], "tmean3": [], "crf18": [], "s2": []}
        for s, (Y, U, V, fps) in videos.items():
            S = core.embed3(Y, bits, KEY, DELTA, R, pos)
            ext = lambda A: core.extract3(A, NBITS, KEY, DELTA, R, pos)[0]
            row["tmean2"].append(ber(ext(vio.temporal_mean(S, 2)), bits))
            row["tmean3"].append(ber(ext(vio.temporal_mean(S, 3)), bits))
            row["crf18"].append(ber(ext(vio.reencode(S, U, V, fps, "libx264", 18)[0]), bits))
            row["s2"].append(ber(ext(vio.gaussian_noise(S, 2)), bits))
        e4b[pos] = {k: float(np.mean(v)) for k, v in row.items()}
        e4b[pos]["per_seq_tmean3"] = row["tmean3"]
        log("E4b", pos, {k: round(v, 2) for k, v in e4b[pos].items() if k != "per_seq_tmean3"})
    J["e4b_ablation_temporal"] = e4b

    # ------------------------------------------------------------ E9
    e9 = {}
    for name, dith in [("plain", False), ("dithered", True)]:
        row = {"clean": [], "s2": [], "s5": [], "tmean3": [], "median3": [], "crf18": []}
        for s, (Y, U, V, fps) in videos.items():
            S = core.embed3(Y, bits, KEY, DELTA, R, dither=dith)
            ext = lambda A: core.extract3(A, NBITS, KEY, DELTA, R, dither=dith)[0]
            row["clean"].append(ber(ext(S), bits))
            row["s2"].append(ber(ext(vio.gaussian_noise(S, 2)), bits))
            row["s5"].append(ber(ext(vio.gaussian_noise(S, 5)), bits))
            row["tmean3"].append(ber(ext(vio.temporal_mean(S, 3)), bits))
            row["median3"].append(ber(ext(vio.median3(S)), bits))
            row["crf18"].append(ber(ext(vio.reencode(S, U, V, fps, "libx264", 18)[0]), bits))
        e9[name] = {k: float(np.mean(v)) for k, v in row.items()}
        log("E9", name, {k: round(v, 2) for k, v in e9[name].items()})
    J["e9_dither_robustness"] = e9

    with open(path, "w") as f:
        json.dump(J, f, indent=1)
    log("saved extra2")


if __name__ == "__main__":
    main()
