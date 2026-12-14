"""
Vectorised embedding / extraction on the luminance volume Y(t, y, x) for the
benchmark experiments.  Same algorithm as stego3d.py, but operating directly on
the native Y plane of YUV 4:2:0 test sequences (no colour conversion).

Methods
  lsb   : spatial LSB replacement at key-selected pixels            (baseline)
  dct2  : frame-wise 8x8 2D-DCT + QIM in 4 mid-frequency coefficients (baseline)
  dct3  : 8x8x8 3D-DCT + QIM in 4 spatio-temporal coefficients        (proposed)
"""
import numpy as np
from scipy.fft import dctn, idctn

B = 8
POS3 = {  # (w, v, u)
    "proposed": [(1, 1, 2), (1, 2, 1), (2, 1, 1), (2, 2, 2)],
    "static":   [(0, 1, 2), (0, 2, 1), (0, 1, 1), (0, 2, 2)],
    "temporal": [(1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0)],
    "lowfreq":  [(1, 0, 1), (1, 1, 0), (1, 1, 1), (2, 1, 1)],
}
POS2 = [(1, 2), (2, 1), (1, 1), (2, 2)]  # (v, u) for the 2D baseline


# ------------------------------------------------------------------ helpers
def _crop(Y, bt=B):
    t, h, w = Y.shape
    return Y[: t // bt * bt, : h // B * B, : w // B * B]


def _order(n_slots, key):
    return np.random.default_rng(key).permutation(n_slots)


def _qim(c, bits, delta):
    off = bits * delta / 2.0
    return delta * np.round((c - off) / delta) + off


def _qim_read(c, delta):
    d0 = np.abs(c - delta * np.round(c / delta))
    d1 = np.abs(c - (delta * np.round((c - delta / 2) / delta) + delta / 2))
    return (d1 < d0).astype(np.uint8)


def encode(bits, r):
    return np.repeat(np.asarray(bits, np.uint8), r)


def decode(raw, r):
    return (raw.reshape(-1, r).sum(1) > r // 2).astype(np.uint8)


# ------------------------------------------------------------ capacity
def capacity_bits(shape, method, r=3, positions=4):
    t, h, w = shape
    if method == "lsb":
        slots = t * h * w
    elif method == "dct2":
        slots = t * (h // B) * (w // B) * positions
    else:
        slots = (t // B) * (h // B) * (w // B) * positions
    return slots // r


# ------------------------------------------------------------ 3D-DCT
def _cubes(Y):
    t, h, w = Y.shape
    nt, nh, nw = t // B, h // B, w // B
    return Y.reshape(nt, B, nh, B, nw, B).transpose(0, 2, 4, 1, 3, 5), (nt, nh, nw)


def _uncubes(C, grid):
    nt, nh, nw = grid
    return C.transpose(0, 3, 1, 4, 2, 5).reshape(nt * B, nh * B, nw * B)


def _dither(n_slots, key, delta):
    """Key-dependent dither, one value per slot, uniform in [0, delta)."""
    return np.random.default_rng([key, 77]).uniform(0, delta, n_slots)


def embed3(Y, bits, key, delta=24.0, r=3, pos="proposed", dither=False):
    P = np.array(POS3[pos])
    Yc = _crop(Y).astype(np.float64)
    C, grid = _cubes(Yc)
    D = dctn(C, axes=(3, 4, 5), norm="ortho")
    flat = D.reshape(-1, B, B, B)
    coded = encode(bits, r)
    n_slots = flat.shape[0] * len(P)
    order = _order(n_slots, key)[: len(coded)]
    cube, p = order // len(P), order % len(P)
    w, v, u = P[p, 0], P[p, 1], P[p, 2]
    d = _dither(n_slots, key, delta)[order] if dither else 0.0
    flat[cube, w, v, u] = _qim(flat[cube, w, v, u] - d, coded, delta) + d
    out = Y.astype(np.float64).copy()
    t, h, ww = Yc.shape
    out[:t, :h, :ww] = _uncubes(idctn(D, axes=(3, 4, 5), norm="ortho"), grid)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def extract3(Y, nbits, key, delta=24.0, r=3, pos="proposed", dither=False):
    P = np.array(POS3[pos])
    C, _ = _cubes(_crop(Y).astype(np.float64))
    flat = dctn(C, axes=(3, 4, 5), norm="ortho").reshape(-1, B, B, B)
    n_slots = flat.shape[0] * len(P)
    order = _order(n_slots, key)[: nbits * r]
    cube, p = order // len(P), order % len(P)
    d = _dither(n_slots, key, delta)[order] if dither else 0.0
    raw = _qim_read(flat[cube, P[p, 0], P[p, 1], P[p, 2]] - d, delta)
    return decode(raw, r), raw


def carrier_coeffs(Y, pos="proposed"):
    """All coefficients at the carrier positions (what an attacker who knows the method sees)."""
    P = np.array(POS3[pos])
    C, _ = _cubes(_crop(Y).astype(np.float64))
    flat = dctn(C, axes=(3, 4, 5), norm="ortho").reshape(-1, B, B, B)
    return flat[:, P[:, 0], P[:, 1], P[:, 2]].ravel()


# ------------------------------------------------------------ 2D-DCT (frame-wise)
def _blocks(Y):
    t, h, w = Y.shape
    nh, nw = h // B, w // B
    return Y.reshape(t, nh, B, nw, B).transpose(0, 1, 3, 2, 4), (t, nh, nw)


def _unblocks(Bk, grid):
    t, nh, nw = grid
    return Bk.transpose(0, 1, 3, 2, 4).reshape(t, nh * B, nw * B)


def embed2(Y, bits, key, delta=24.0, r=3):
    P = np.array(POS2)
    Yc = _crop(Y, 1).astype(np.float64)
    Bk, grid = _blocks(Yc)
    D = dctn(Bk, axes=(3, 4), norm="ortho")
    flat = D.reshape(-1, B, B)
    coded = encode(bits, r)
    order = _order(flat.shape[0] * len(P), key)[: len(coded)]
    blk, p = order // len(P), order % len(P)
    flat[blk, P[p, 0], P[p, 1]] = _qim(flat[blk, P[p, 0], P[p, 1]], coded, delta)
    out = Y.astype(np.float64).copy()
    t, h, w = Yc.shape
    out[:t, :h, :w] = _unblocks(idctn(D, axes=(3, 4), norm="ortho"), grid)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def extract2(Y, nbits, key, delta=24.0, r=3):
    P = np.array(POS2)
    Bk, _ = _blocks(_crop(Y, 1).astype(np.float64))
    flat = dctn(Bk, axes=(3, 4), norm="ortho").reshape(-1, B, B)
    order = _order(flat.shape[0] * len(P), key)[: nbits * r]
    blk, p = order // len(P), order % len(P)
    raw = _qim_read(flat[blk, P[p, 0], P[p, 1]], delta)
    return decode(raw, r), raw


# ------------------------------------------------------------ LSB
def embed_lsb(Y, bits, key, r=3):
    coded = encode(bits, r)
    flat = Y.reshape(-1).copy()
    idx = _order(flat.size, key)[: len(coded)]
    flat[idx] = (flat[idx] & 0xFE) | coded
    return flat.reshape(Y.shape)


def extract_lsb(Y, nbits, key, r=3):
    flat = Y.reshape(-1)
    idx = _order(flat.size, key)[: nbits * r]
    raw = (flat[idx] & 1).astype(np.uint8)
    return decode(raw, r), raw


# ------------------------------------------------------------ dispatcher
def embed(method, Y, bits, key, delta=24.0, r=3, pos="proposed"):
    if method == "lsb":
        return embed_lsb(Y, bits, key, r)
    if method == "dct2":
        return embed2(Y, bits, key, delta, r)
    return embed3(Y, bits, key, delta, r, pos)


def extract(method, Y, nbits, key, delta=24.0, r=3, pos="proposed"):
    if method == "lsb":
        return extract_lsb(Y, nbits, key, r)
    if method == "dct2":
        return extract2(Y, nbits, key, delta, r)
    return extract3(Y, nbits, key, delta, r, pos)
