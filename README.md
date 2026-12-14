# Video Steganography in the 3D-DCT Domain

**Hide a secret message inside a video treated as a spatio-temporal cube V(x, y, t).**
The luminance of the video is split into 8×8×8 cubes (8×8 pixels × 8 frames), each cube is transformed
by a 3D discrete cosine transform (3D-DCT), and the message bits are written into four mid-frequency
coefficients per cube with **key-dithered quantisation index modulation (QIM)**. Extraction is **blind**:
only the stego video and the secret key are needed, not the original video.

This repository contains the implementation, an interactive dashboard and the complete benchmark behind the paper

> M. Albajawee and O. F. Rashid, *"Where in Time Should a Secret Hide? Blind Video Steganography in the
> 3D-DCT Domain with Key-Dithered QIM: Temporal-Frequency Analysis and a Reproducible Benchmark,"* manuscript, 2026.

**Authors:** Mohammed Albajawee · Supervisor: Dr. Omar Fitian Rashid

![Pipeline](bench/results/fig_framework.png)

## Highlights

- **Blind 3D-DCT QIM embedding** with a key-seeded permutation, key-dithered quantisers and a repetition code.
- **Two carrier sets that differ only in temporal frequency.** Temporal-AC (`w ≥ 1`) and temporal-DC (`w = 0`).
  Temporal-DC hides a pattern that is constant over the 8 frames of a cube: it cuts flicker by 82 % and
  survives frame blending far better.
- **Reproducible benchmark** on 8 Xiph.org CIF sequences, 12 attacks (noise, filtering, temporal blending,
  H.264 and H.265 re-encoding), a strength sweep, a carrier ablation, key-sensitivity and detectability tests.
- **Streamlit dashboard** with explanations: upload your own video, hide, extract and test robustness.

![The video seen as a cube: residual in the x–t plane](bench/results/fig_xt.png)

## Key results

Equal payload of 512 bytes per 64 CIF frames (Δ = 24, r = 3), mean over 8 sequences. BER is the bit error
rate of the decoded message (50 % = guessing).

| Method | PSNR-Y (dB) | TRV (flicker) ↓ | Gaussian σ=5 | Salt & pepper 1 % | Mean 3×3 | Temporal blend (3 frames) | H.264 CRF 18 |
|---|---|---|---|---|---|---|---|
| Spatial LSB | 78.37 | 0.002 | 50.2 % | **0.0 %** | 50.0 % | 48.6 % | 50.2 % |
| 2D-DCT QIM (frame-wise) | 58.11 | 0.129 | **14.3 %** | 13.9 % | **25.3 %** | 35.3 % | **25.0 %** |
| 3D-AC QIM (ours) | 57.77 | 0.107 | 16.3 % | 43.9 % | 31.7 % | 12.7 % | 33.0 % |
| **3D-DC QIM (ours)** | 57.48 | **0.023** | 17.2 % | 46.5 % | 32.6 % | **4.1 %** | 27.9 % |

What the numbers say, without spin:

- 2D and 3D QIM spend the same distortion budget: about 58 dB PSNR, matching the analytical prediction.
- 3D embedding wins clearly on **flicker** and **temporal processing**.
- Frame-wise 2D embedding stays better against **impulse noise, spatial filtering and H.264**.
- No configuration survives re-encoding at typical sharing quality (CRF ≥ 23) at this strength. With Δ = 96 and
  r = 9 a 128-byte message survives H.264 CRF 18 without error in up to 7 of 8 sequences at about 47 dB.
- Plain QIM leaves a detectable lattice pattern (ρ ≥ 0.88). Key-dithering removes it (ρ ≤ 0.044), raising the
  BER by at most 0.4 percentage points.

All raw numbers are in [`bench/results/bench.json`](bench/results/bench.json).

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/<your-user>/video-steganography-3d-dct.git
cd video-steganography-3d-dct
pip install -r requirements.txt
```

## Quick start

### Command line

```bash
python stego3d.py demo                                   # synthetic cover video, hide, extract, figures in results/
python stego3d.py hide cover.mp4 stego.avi "my secret" --key 1234
python stego3d.py extract stego.avi --key 1234
python stego3d.py hide cover.mp4 stego.avi "my secret" --key 1234 --carriers dc   # low-flicker carriers
```

Options (must be identical for `hide` and `extract`): `--key`, `--carriers {ac,dc}`,
`--delta` (default 24 for `ac`, 32 for `dc`), `--repeat` (default 3) and `--no-dither`.

The stego video is written as **lossless FFV1 AVI**. Converting it to MP4, or sending it through a messenger,
re-compresses it and destroys the message.

### Python

```python
import stego3d as s

cover = s.read_video("cover.mp4")                        # (T, H, W, 3) BGR uint8
stego = s.hide(cover, "my secret", key=1234, carriers="dc")
s.write_video("stego.avi", stego)

print(s.extract(s.read_video("stego.avi"), key=1234, carriers="dc"))
print(s.capacity_bytes(cover.shape), "bytes capacity")
```

### Dashboard

```bash
python -m streamlit run app.py        # or double-click run_dashboard.bat (Windows) / ./run_dashboard.sh
```

Opens <http://localhost:8501> with four tabs:
- **How it works:** the cube, the 3D-DCT and an interactive QIM ruler.
- **Hide a message:** upload a video (MP4, AVI, MOV, MKV, WEBM) or use the demo video.
- **Extract a message.**
- **Robustness test.**

## Reproducing the benchmark

```bash
python scripts/download_dataset.py    # 8 Xiph.org CIF sequences (~330 MB) -> dataset/
python bench/run_bench.py             # E1–E5: fidelity, capacity, 11 attacks, Δ sweep, carrier ablation, keys
python bench/run_extra.py             # E6–E8: temporal blending, compression-robust profile, detectability
python bench/run_extra2.py            # E4b, E9: carrier sets under temporal attacks, cost of dithering
python bench/run_extra3.py            # full benchmark of the temporal-DC configuration
python bench/figs.py                  # all figures -> bench/results/
```

H.264/H.265 re-encoding uses the FFmpeg binary shipped with `imageio-ffmpeg` (libx264 / libx265, preset
*medium*); most of the run time is spent on re-encoding. `bench/core.py` is the vectorised
implementation used for the experiments; it works on the native Y plane of YUV 4:2:0 video, without colour
conversion.

## Tests

```bash
pip install pytest
python -m pytest -q
```

The tests cover the hide/extract round trip for every carrier set and dither setting, wrong-key behaviour,
capacity limits, the distortion formula and the effect of dithering on the lattice statistic. They run on
GitHub Actions for every push.

## Repository layout

```
stego3d.py              core embedder for colour videos + command-line interface
app.py                  Streamlit dashboard
demo.py                 demo pipeline and explanatory figures (results/)
bench/
  core.py, vio.py       vectorised methods (LSB, 2D-DCT QIM, 3D-DCT QIM), Y4M I/O and attacks
  run_bench.py ...      experiment scripts (E1–E9)
  figs.py               figure generation
  results/              bench.json (all measured numbers), margin.json and the paper figures
scripts/download_dataset.py
tests/                  pytest suite
```

## Limitations and security notes

- **Synchronisation:** cube alignment assumes that no frames are dropped, inserted or resampled.
- **Steganalysis:** detectability was assessed only with key sensitivity and a first-order lattice statistic,
  not with rich-model or CNN steganalysis.
- **Randomness:** the permutation and dither come from NumPy's PCG64 generator, which is not cryptographically
  secure. For real secrets, derive the key with a key-derivation function and **encrypt the message before
  hiding it**.
- The benchmark covers 64-frame CIF clips and the luminance channel only.

## Citation

If you use this code, please cite:

```bibtex
@unpublished{albajawee2026where,
  author = {Albajawee, Mohammed and Rashid, Omar Fitian},
  title  = {Where in Time Should a Secret Hide? Blind Video Steganography in the 3D-DCT Domain with
            Key-Dithered QIM: Temporal-Frequency Analysis and a Reproducible Benchmark},
  note   = {Manuscript},
  year   = {2026}
}
```

## License and acknowledgments

The code is released under the [MIT License](LICENSE). The test sequences are provided by the
[Xiph.org Video Test Media](https://media.xiph.org/video/derf/) collection and are not redistributed here.
