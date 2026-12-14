"""Tests for the colour-video embedder used by the CLI and the dashboard (stego3d.py)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stego3d as s  # noqa: E402

MSG = "Hello! رسالة سرية — 3D-DCT 🎬"


@pytest.fixture(scope="module")
def cover():
    return s.make_cover_video(None, n=32, h=96, w=128)


def test_text_bits_roundtrip():
    text, n = s.bits_to_text(s.text_to_bits(MSG))
    assert text == MSG and n == len(MSG.encode("utf-8"))


@pytest.mark.parametrize("carriers", ["ac", "dc"])
@pytest.mark.parametrize("dither", [True, False])
def test_hide_extract_roundtrip(cover, carriers, dither):
    stego = s.hide(cover, MSG, 1234, carriers=carriers, dither=dither)
    assert stego.shape == cover.shape and stego.dtype == np.uint8
    assert s.psnr(cover, stego) > 40
    assert s.extract(stego, 1234, carriers=carriers, dither=dither) == MSG


def test_wrong_key_or_settings_fail(cover):
    stego = s.hide(cover, MSG, 1234)
    assert s.extract(stego, 1235) != MSG
    assert s.extract(stego, 1234, carriers="dc") != MSG
    assert s.extract(stego, 1234, dither=False) != MSG


def test_capacity_is_enforced(cover):
    cap = s.capacity_bytes(cover.shape)
    assert cap > 0
    with pytest.raises(ValueError):
        s.hide(cover, "x" * (cap + 1), 1)


def test_unknown_carrier_set(cover):
    with pytest.raises(ValueError):
        s.hide(cover, MSG, 1, carriers="xyz")
