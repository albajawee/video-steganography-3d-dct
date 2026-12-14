"""Tests for the vectorised benchmark implementation (bench/core.py) on a synthetic luminance volume."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import core  # noqa: E402

KEY, DELTA, R = 2026, 24.0, 3


@pytest.fixture(scope="module")
def video():
    """Smooth moving pattern plus mild texture, 32 frames of 96x128 (luminance only)."""
    t, y, x = np.mgrid[0:32, 0:96, 0:128].astype(np.float64)
    rng = np.random.default_rng(0)
    Y = 128 + 50 * np.sin(x / 13 + t / 5) * np.cos(y / 11 - t / 7) + rng.normal(0, 4, x.shape)
    return np.clip(np.round(Y), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def bits():
    return np.random.default_rng(1).integers(0, 2, 512).astype(np.uint8)


def ber(a, b):
    return 100.0 * np.mean(a != b)


def test_capacity(video):
    assert core.capacity_bits(video.shape, "dct3", R) == (32 // 8) * (96 // 8) * (128 // 8) * 4 // R
    assert core.capacity_bits(video.shape, "dct2", R) == 8 * core.capacity_bits(video.shape, "dct3", R)


@pytest.mark.parametrize("method", ["lsb", "dct2", "dct3"])
def test_methods_decode_without_attack(video, bits, method):
    S = core.embed(method, video, bits, KEY, DELTA, R)
    dec, _ = core.extract(method, S, len(bits), KEY, DELTA, R)
    assert ber(dec, bits) == 0


@pytest.mark.parametrize("pos", ["proposed", "static", "temporal", "lowfreq"])
@pytest.mark.parametrize("dither", [False, True])
def test_carrier_sets(video, bits, pos, dither):
    S = core.embed3(video, bits, KEY, 32.0, R, pos, dither=dither)
    dec, _ = core.extract3(S, len(bits), KEY, 32.0, R, pos, dither=dither)
    # the spatially flat temporal-only set loses the most QIM margin to integer rounding (paper, Sec. V-D/E)
    assert ber(dec, bits) <= (1.0 if pos == "temporal" else 0.0)


def test_wrong_key_gives_chance_level(video, bits):
    S = core.embed3(video, bits, KEY, DELTA, R)
    dec, _ = core.extract3(S, len(bits), KEY + 1, DELTA, R)
    assert 30 < ber(dec, bits) < 70


def test_distortion_matches_theory(video):
    """PSNR of the embedding should be close to 10 log10(255^2 / (n r Δ² / 12 N)) (paper, Eq. 8)."""
    nb = core.capacity_bits(video.shape, "dct3", R)
    full = np.random.default_rng(2).integers(0, 2, nb).astype(np.uint8)
    S = core.embed3(video, full, KEY, DELTA, R)
    mse = np.mean((S.astype(float) - video) ** 2)
    pred = nb * R * DELTA ** 2 / 12 / video.size
    assert abs(10 * np.log10(pred / mse)) < 1.5   # within 1.5 dB (integer rounding is not modelled)


def test_dither_hides_the_lattice(video):
    nb = core.capacity_bits(video.shape, "dct3", R)
    full = np.random.default_rng(3).integers(0, 2, nb).astype(np.uint8)

    def rho(c):
        return abs(np.mean(np.exp(2j * np.pi * c / (DELTA / 2))))

    plain = core.carrier_coeffs(core.embed3(video, full, KEY, DELTA, R))
    dith = core.carrier_coeffs(core.embed3(video, full, KEY, DELTA, R, dither=True))
    assert rho(plain) > 0.8
    assert rho(dith) < 0.1
