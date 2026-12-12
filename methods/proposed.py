#!/usr/bin/env python3
"""Manuscript-faithful dual-domain Hessenberg watermarking (Eqs. 1–15).

Dependencies: numpy, scipy, pillow.
Reimplementation, not the authors' original code. See implementation notes below.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.linalg import hessenberg

BLOCK_SIZE = 4


@dataclass(frozen=True)
class Parameters:
    q: float = 17.528
    m_Q: float = 0.0088
    m_H: float = 0.300

    def __post_init__(self):
        if not np.isfinite([self.q, self.m_Q, self.m_H]).all():
            raise ValueError("Parameters must be finite.")
        if self.q <= 0 or self.m_Q <= 0 or not 0 < self.m_H <= self.q / 4:
            raise ValueError("Require q > 0, m_Q > 0 and 0 < m_H <= q/4.")


DEFAULT = Parameters()


def arnold_transform(watermark, iterations, inverse=False):
    """Eqs. (2)–(3); x is column, y is row; move each pixel to (s,t)."""
    out = np.asarray(watermark).copy()
    if out.ndim != 2 or out.shape[0] != out.shape[1] or not out.size:
        raise ValueError("Watermark must be a nonempty square array.")
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError("Arnold iterations must be a nonnegative integer.")
    n = out.shape[0]
    y, x = np.indices(out.shape)
    if inverse:
        s, t = (2*x-y) % n, (-x+y) % n
    else:
        s, t = (x+y) % n, (x+2*y) % n
    for _ in range(iterations):
        moved = np.empty_like(out)
        moved[t, s] = out[y, x]
        out = moved
    return out


def select_blocks(height, width, count, key):
    """Deterministic SHA-256 hash-ranked block permutation.

    The manuscript does not specify the byte encoding or permutation procedure.
    Here K1 is UTF-8, and each row-major block index is an 8-byte big-endian
    integer. Sort SHA-256(length(K1)||K1||index), with index as tie-breaker.
    """
    if min(height, width) < 4 or height % 4 or width % 4:
        raise ValueError("Host dimensions must be multiples of 4.")
    if not isinstance(key, str) or not key:
        raise ValueError("A nonempty string key K1 is required.")
    total = (height // 4) * (width // 4)
    if not 0 <= count <= total:
        raise ValueError(f"Payload exceeds capacity of {total} bits.")
    k = key.encode("utf-8")
    prefix = len(k).to_bytes(8, "big") + k
    order = sorted(range(total), key=lambda i: (
        hashlib.sha256(prefix + i.to_bytes(8, "big")).digest(), i))
    cols = width // 4
    return [(4*(i//cols), 4*(i%cols)) for i in order[:count]]


def q_candidate(Q, H, bit, p=DEFAULT):
    """Eqs. (4)–(7), including literal sign(0)=0; no reorthogonalization."""
    a22, a32 = abs(Q[1, 1]), abs(Q[2, 1])
    Qp = Q.copy()
    satisfied = (a22 > a32 + p.m_Q if bit == 1 else a32 > a22 + p.m_Q)
    if not satisfied:
        avg = (a22 + a32) / 2
        direction = 2*int(bit)-1
        Qp[1, 1] = np.sign(Q[1, 1]) * (avg + direction*p.m_Q/2)
        Qp[2, 1] = np.sign(Q[2, 1]) * (avg - direction*p.m_Q/2)
    return Qp @ H @ Qp.T


def h_candidate(Q, H, bit, p=DEFAULT):
    """Eqs. (8)–(11), with the original modular update."""
    Hp = H.copy()
    z = H[1, 1] % p.q
    if bit == 1:
        safe = p.q/2 + p.m_H <= z <= p.q - p.m_H
        target = 3*p.q/4
    else:
        safe = p.m_H <= z <= p.q/2 - p.m_H
        target = p.q/4
    if not safe:
        delta = ((target-z+p.q/2) % p.q) - p.q/2
        Hp[1, 1] += delta
    return Q @ Hp @ Q.T


def embed_block(block, bit, p=DEFAULT):
    """Eqs. (1), (12), (13). Compare floating-point candidate SSE."""
    A = np.asarray(block, dtype=np.float64)
    if A.shape != (4, 4) or bit not in (0, 1):
        raise ValueError("Expected a 4x4 block and a binary bit.")
    H, Q = hessenberg(A, calc_q=True)  # SciPy returns H first, Q second.
    A1 = q_candidate(Q, H, bit, p)
    A2 = h_candidate(Q, H, bit, p)
    DQ = float(np.sum((A-A1)**2))
    DH = float(np.sum((A-A2)**2))
    # Strict inequality from Eq. (12): ties select H.
    if DQ < DH:
        return A1, 0
    return A2, 1


def extract_block(block, flag, p=DEFAULT):
    """Eqs. (14)–(15), with F=0 -> Q and F=1 -> H."""
    A = np.asarray(block, dtype=np.float64)
    if A.shape != (4, 4) or flag not in (0, 1):
        raise ValueError("Expected a 4x4 block and a binary flag.")
    H, Q = hessenberg(A, calc_q=True)
    if flag == 0:
        return int(abs(Q[1, 1]) > abs(Q[2, 1]))
    return int(H[1, 1] % p.q >= p.q/2)


def _validate_host(host):
    host = np.asarray(host)
    if host.dtype != np.uint8 or host.ndim != 3 or host.shape[2] != 3:
        raise ValueError("Host must be an RGB uint8 image (height,width,3).")
    return host


def embed(host, watermark, key, iterations=7, p=DEFAULT, *, mode="dual", diagnostics=None):
    """Return watermarked RGB image and flags, in scrambled-bit order."""
    host = _validate_host(host)
    w = np.asarray(watermark)
    if w.ndim != 2 or not w.size or w.shape[0] != w.shape[1] or not np.isin(w, [0, 1]).all():
        raise ValueError("Watermark must be a nonempty square binary (0/1) array.")
    if mode not in ("dual", "q_only", "h_only"):
        raise ValueError("Unknown experimental mode")
    bits = arnold_transform(w.astype(np.uint8), iterations).ravel(order="C")
    positions = select_blocks(*host.shape[:2], bits.size, key)
    out = host.copy()
    flags = np.empty(bits.size, dtype=np.uint8)
    for i, ((r, c), bit) in enumerate(zip(positions, bits)):
        block = host[r:r+4, c:c+4, 2]
        if mode == "dual" and diagnostics is None:
            candidate, flag = embed_block(block, int(bit), p)
        else:
            A = block.astype(float)
            H, Q = hessenberg(A, calc_q=True)
            a1, a2 = q_candidate(Q, H, int(bit), p), h_candidate(Q, H, int(bit), p)
            d1, d2 = float(np.sum((A-a1)**2)), float(np.sum((A-a2)**2))
            flag = 0 if mode == "q_only" or (mode == "dual" and d1 < d2) else 1
            candidate = a1 if flag == 0 else a2
            if diagnostics is not None:
                diagnostics.append(dict(index=i, row=r, col=c, bit=int(bit), flag=flag,
                    d_q=d1, d_h=d2, d_selected=d1 if flag == 0 else d2,
                    d_quantized=float(np.sum((A-np.clip(np.rint(candidate),0,255))**2))))
        # Explicit implementation convention: nearest integer, then saturate.
        out[r:r+4, c:c+4, 2] = np.clip(np.rint(candidate), 0, 255).astype(np.uint8)
        flags[i] = flag
    return out, flags


def extract(watermarked, flags, watermark_size, key, iterations=7, p=DEFAULT):
    """Extract without the original host; the auxiliary flag file is required."""
    image = _validate_host(watermarked)
    n = int(watermark_size)
    flags = np.asarray(flags)
    if n <= 0 or flags.shape != (n*n,) or not np.isin(flags, [0, 1]).all():
        raise ValueError("Expected one binary flag per watermark bit.")
    positions = select_blocks(*image.shape[:2], n*n, key)
    bits = np.array([extract_block(image[r:r+4, c:c+4, 2], int(f), p)
                     for (r, c), f in zip(positions, flags)], dtype=np.uint8)
    return arnold_transform(bits.reshape(n, n), iterations, inverse=True)


def metrics(host, watermarked, watermark, recovered):
    """RGB PSNR, explicitly defined 0/1 cosine NC, and diagnostic BER.

    The paper does not state the NC convention; these values are not asserted
    to be directly comparable to its figures. BER is a diagnostic only.
    """
    mse = np.mean((host.astype(float)-watermarked.astype(float))**2)
    a = np.asarray(watermark, dtype=float).ravel()
    b = np.asarray(recovered, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError("Watermark dimensions differ.")
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return {"psnr_rgb_db": float(10*np.log10(255**2/mse)) if mse else None,
            "nc_binary_cosine": float(np.clip(np.dot(a, b)/denom, 0, 1)) if denom else None,
            "bit_errors": int(np.count_nonzero(a != b)),
            "ber": float(np.mean(a != b))}


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def read_watermark(path):
    with Image.open(path) as image:
        return (np.asarray(image.convert("L")) >= 128).astype(np.uint8)


def save_rgb(path, image):
    # Lossless storage is needed for an attack-free baseline.
    if Path(path).suffix.lower() != ".png":
        raise ValueError("Use a .png output for lossless storage.")
    Image.fromarray(image).save(path)


def save_watermark(path, bits):
    if Path(path).suffix.lower() != ".png":
        raise ValueError("Use a .png output for the recovered watermark.")
    Image.fromarray(np.asarray(bits, dtype=np.uint8)*255).save(path)


def save_flags(path, flags):
    with open(path, "wb") as f:
        np.save(f, np.asarray(flags, dtype=np.uint8), allow_pickle=False)


def self_test():
    rng = np.random.default_rng(42)
    w = rng.integers(0, 2, (32, 32), dtype=np.uint8)
    assert np.array_equal(arnold_transform(arnold_transform(w, 7), 7, True), w)
    assert np.array_equal(arnold_transform(w, 24), w)
    pos = select_blocks(512, 512, 1024, "test-key")
    assert len(set(pos)) == 1024 and pos == select_blocks(512, 512, 1024, "test-key")
    assert pos != select_blocks(512, 512, 1024, "wrong-key")
    for _ in range(200):
        A = rng.integers(0, 256, (4, 4)).astype(float)
        H, Q = hessenberg(A, calc_q=True)
        assert np.allclose(A, Q @ H @ Q.T)
        for bit in (0, 1):
            a1, a2 = q_candidate(Q, H, bit), h_candidate(Q, H, bit)
            d1, d2 = np.sum((a1-A)**2), np.sum((a2-A)**2)
            chosen, flag = embed_block(A, bit)
            assert flag == (0 if d1 < d2 else 1)
            assert np.allclose(chosen, a1 if flag == 0 else a2)
            assert d2 <= DEFAULT.q**2/4 + 1e-8
            assert extract_block(a2, 1) == bit  # float H candidate, random blocks
    # End-to-end test. Measure decoding failures, do not hide or repair them.
    host = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    marked, flags = embed(host, w, "test-key")
    recovered = extract(marked, flags, 32, "test-key")
    assert marked.dtype == np.uint8 and recovered.shape == w.shape
    assert np.array_equal(marked[:, :, :2], host[:, :, :2])
    assert np.array_equal(embed(host, w, "test-key")[0], marked)
    return {"structural_checks": "PASS", "test_host": "synthetic uniform random RGB",
            "q_blocks": int(np.count_nonzero(flags == 0)),
            "h_blocks": int(np.count_nonzero(flags == 1)),
            **metrics(host, marked, w, recovered)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("embed")
    e.add_argument("host"); e.add_argument("watermark"); e.add_argument("output"); e.add_argument("flags")
    x = sub.add_parser("extract")
    x.add_argument("watermarked"); x.add_argument("flags"); x.add_argument("output")
    x.add_argument("--size", type=int, default=32)
    for cmd in (e, x):
        cmd.add_argument("--key", required=True)
        cmd.add_argument("--iterations", type=int, default=7)
        cmd.add_argument("--q", type=float, default=DEFAULT.q)
        cmd.add_argument("--mq", type=float, default=DEFAULT.m_Q)
        cmd.add_argument("--mh", type=float, default=DEFAULT.m_H)
    sub.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "self-test":
        print(json.dumps(self_test(), indent=2)); return
    p = Parameters(args.q, args.mq, args.mh)
    if args.command == "embed":
        host, w = read_rgb(args.host), read_watermark(args.watermark)
        marked, flags = embed(host, w, args.key, args.iterations, p)
        save_rgb(args.output, marked); save_flags(args.flags, flags)
        recovered = extract(read_rgb(args.output), flags, w.shape[0], args.key, args.iterations, p)
        print(json.dumps({"q_blocks": int(np.sum(flags == 0)), "h_blocks": int(np.sum(flags == 1)),
                          **metrics(host, marked, w, recovered)}, indent=2))
    else:
        flags = np.load(args.flags, allow_pickle=False)
        recovered = extract(read_rgb(args.watermarked), flags, args.size, args.key, args.iterations, p)
        save_watermark(args.output, recovered)


if __name__ == "__main__":
    main()
