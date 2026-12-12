#!/usr/bin/env python3
"""Array adapter of Hess_new_SHA_edit.py; RGB input, original blue-channel algorithm.
No conditional embedding, reorthogonalization, tuning, or repair.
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
WM_SIZE = 32
PRIVATE_KEY = "KB123"
ARNOLD_ITER = 10
ALGORITHM_ID = "hess_sha_reference_v1"


@dataclass(frozen=True)
class Parameters:
    q: float = 25
    T: float = 0.04
    redundancy: int = 5

    def __post_init__(self):
        if not np.isfinite([self.q, self.T]).all() or self.q <= 0 or self.T <= 0:
            raise ValueError("Require finite positive q and T.")
        if not isinstance(self.redundancy, (int, np.integer)) or self.redundancy != 5:
            raise ValueError("The reference uses exactly five repetitions.")


DEFAULT = Parameters()


def capacity_bits(height, width, p=DEFAULT):
    return ((height // BLOCK_SIZE) * (width // BLOCK_SIZE)) // p.redundancy


def arnold_transform(watermark, iterations, inverse=False):
    """Reference convention: x is the first array index, y the second."""
    out = np.asarray(watermark).copy()
    if out.ndim != 2 or out.shape[0] != out.shape[1] or not out.size:
        raise ValueError("Watermark must be a nonempty square array.")
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError("Arnold iterations must be a nonnegative integer.")
    n = out.shape[0]
    x, y = np.indices(out.shape)
    if inverse:
        s, t = (2*x-y) % n, (-x+y) % n
    else:
        s, t = (x+y) % n, (x+2*y) % n
    for _ in range(iterations):
        moved = np.zeros_like(out)
        moved[s, t] = out[x, y]
        out = moved
    return out


def select_blocks(height, width, count, key):
    """Reference SHA-512 first 64 bits, logistic map r=3.99, 100 warmup steps."""
    cols, rows = width // BLOCK_SIZE, height // BLOCK_SIZE
    total = cols * rows
    if not 0 <= count <= total:
        raise ValueError(f"Capacity insufficient: Need {count} blocks, but image only has {total}.")
    x = int.from_bytes(hashlib.sha512(key.encode("utf-8")).digest()[:8], "big") / (2**64)
    r = 3.99
    for _ in range(100):
        x = r * x * (1 - x)
    seq = np.zeros(total)
    for i in range(total):
        x = r * x * (1 - x)
        seq[i] = x
    return [(int(i // cols) * BLOCK_SIZE, int(i % cols) * BLOCK_SIZE)
            for i in np.argsort(seq)[:count]]


def q_candidate(Q, H, bit, p=DEFAULT):
    Q1 = Q.copy()
    q22, q32 = Q1[1, 1], Q1[2, 1]
    avgQ = (abs(q22) + abs(q32)) / 2
    sq22, sq32 = np.sign(q22), np.sign(q32)
    if bit == 1:
        Q1[1, 1] = sq22 * (avgQ + p.T / 2)
        Q1[2, 1] = sq32 * (avgQ - p.T / 2)
    else:
        Q1[1, 1] = sq22 * (avgQ - p.T / 2)
        Q1[2, 1] = sq32 * (avgQ + p.T / 2)
    return Q1 @ H @ Q1.T


def h_candidate(Q, H, bit, p=DEFAULT):
    H2 = H.copy()
    h22, q = H2[1, 1], p.q
    z = h22 % q
    if bit == 0:
        if z < 3 * q / 4:
            H2[1, 1] = h22 + (q / 4) - z
        else:
            H2[1, 1] = h22 + (5 * q / 4) - z
    else:
        if z < q / 4:
            H2[1, 1] = h22 - (q / 4) - z
        else:
            H2[1, 1] = h22 + (3 * q / 4) - z
    return Q @ H2 @ Q.T


def embed_block(block, bit, p=DEFAULT):
    A = np.asarray(block, dtype=np.float64)
    if A.shape != (4, 4) or bit not in (0, 1):
        raise ValueError("Expected a 4x4 block and a binary bit.")
    H, Q = hessenberg(A, calc_q=True)
    A1, A2 = q_candidate(Q, H, bit, p), h_candidate(Q, H, bit, p)
    if np.mean((A-A1)**2) <= np.mean((A-A2)**2):
        return A1, 0
    return A2, 1


def extract_block(block, flag, p=DEFAULT):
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


def embed(host, watermark, key=PRIVATE_KEY, iterations=ARNOLD_ITER, p=DEFAULT, *, mode="dual", diagnostics=None):
    """Original embedding with one flag per repeated bit. Q/H-only are ablations."""
    host = _validate_host(host)
    w = np.asarray(watermark)
    if w.ndim != 2 or not w.size or w.shape[0] != w.shape[1] or not np.isin(w, [0, 1]).all():
        raise ValueError("Watermark must be a nonempty square binary (0/1) array.")
    if mode not in ("dual", "q_only", "h_only"):
        raise ValueError("Unknown experimental mode")
    bits = np.repeat(arnold_transform(w.astype(np.uint8), iterations).ravel(), p.redundancy)
    positions = select_blocks(*host.shape[:2], bits.size, key)
    channel = host[:, :, 2].astype(np.float64)
    flags = np.empty(bits.size, dtype=np.uint8)
    for i, ((r, c), bit) in enumerate(zip(positions, bits)):
        A = channel[r:r+4, c:c+4].copy()
        # Reference silently skips failed blocks, which corrupts flag alignment.
        # Fail explicitly instead; no successful block is changed by this guard.
        H, Q = hessenberg(A, calc_q=True)
        a1, a2 = q_candidate(Q, H, bit, p), h_candidate(Q, H, bit, p)
        e1, e2 = np.mean((A-a1)**2), np.mean((A-a2)**2)
        flag = 0 if mode == "q_only" or (mode == "dual" and e1 <= e2) else 1
        candidate = a1 if flag == 0 else a2
        channel[r:r+4, c:c+4] = np.clip(candidate, 0, 255)
        flags[i] = flag
        if diagnostics is not None:
            d1, d2 = float(np.sum((A-a1)**2)), float(np.sum((A-a2)**2))
            diagnostics.append(dict(index=i, payload_index=i//p.redundancy, repetition=i%p.redundancy,
                row=r, col=c, bit=int(bit), flag=flag, d_q=d1, d_h=d2,
                d_selected=d1 if flag == 0 else d2,
                d_quantized=float(np.sum((A-np.round(channel[r:r+4,c:c+4]))**2))))
    out = host.copy()
    out[:, :, 2] = np.round(channel).astype(np.uint8)
    return out, flags


def extract(watermarked, flags, watermark_size, key=PRIVATE_KEY, iterations=ARNOLD_ITER, p=DEFAULT):
    image = _validate_host(watermarked)
    n = int(watermark_size)
    flags = np.asarray(flags)
    count = n*n*p.redundancy
    if n <= 0 or flags.shape != (count,) or not np.isin(flags, [0, 1]).all():
        raise ValueError("Expected five binary flags per watermark bit.")
    positions = select_blocks(*image.shape[:2], count, key)
    channel = image[:, :, 2].astype(np.float64)
    bits = []
    for (r, c), flag in zip(positions, flags):
        try:
            bits.append(extract_block(channel[r:r+4, c:c+4], int(flag), p))
        except Exception:
            bits.append(0)  # Original extraction fallback.
    votes = np.asarray(bits).reshape(n*n, p.redundancy)
    recovered = (votes.sum(axis=1) > p.redundancy / 2).astype(np.uint8)
    return arnold_transform(recovered.reshape(n, n), iterations, inverse=True)


def metrics(host, watermarked, watermark, recovered):
    """RGB PSNR, explicitly defined 0/1 cosine NC, and diagnostic BER.

    NC follows the reference binary cosine convention. BER is diagnostic only.
    """
    mse = np.mean((host.astype(float)-watermarked.astype(float))**2)
    a = np.asarray(watermark, dtype=float).ravel()
    b = np.asarray(recovered, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError("Watermark dimensions differ.")
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return {"psnr_rgb_db": float(10*np.log10(255**2/mse)) if mse else float("inf"),
            "nc_binary_cosine": float(np.clip(np.dot(a, b)/denom, 0, 1)) if denom else float(np.array_equal(a, b)),
            "bit_errors": int(np.count_nonzero(a != b)),
            "ber": float(np.mean(a != b))}


def read_rgb(path):
    import cv2
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read host: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_watermark(path, size=WM_SIZE):
    import cv2
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read watermark: {path}")
    return (cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)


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
    assert np.array_equal(arnold_transform(arnold_transform(w, ARNOLD_ITER), ARNOLD_ITER, True), w)
    assert np.array_equal(arnold_transform(w, 24), w)
    pos = select_blocks(512, 512, 5120, "test-key")
    assert len(set(pos)) == 5120 and pos == select_blocks(512, 512, 5120, "test-key")
    assert pos != select_blocks(512, 512, 1024, "wrong-key")
    for _ in range(200):
        A = rng.integers(0, 256, (4, 4)).astype(float)
        H, Q = hessenberg(A, calc_q=True)
        assert np.allclose(A, Q @ H @ Q.T)
        for bit in (0, 1):
            a1, a2 = q_candidate(Q, H, bit), h_candidate(Q, H, bit)
            d1, d2 = np.sum((a1-A)**2), np.sum((a2-A)**2)
            chosen, flag = embed_block(A, bit)
            assert flag == (0 if d1 <= d2 else 1)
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
    e.add_argument("--size", type=int, default=WM_SIZE)
    e.add_argument("host"); e.add_argument("watermark"); e.add_argument("output"); e.add_argument("flags")
    x = sub.add_parser("extract")
    x.add_argument("watermarked"); x.add_argument("flags"); x.add_argument("output")
    x.add_argument("--size", type=int, default=32)
    for cmd in (e, x):
        cmd.add_argument("--key", default=PRIVATE_KEY)
        cmd.add_argument("--iterations", type=int, default=ARNOLD_ITER)
        cmd.add_argument("--q", type=float, default=DEFAULT.q)
        cmd.add_argument("--T", "--mq", dest="T", type=float, default=DEFAULT.T)
    sub.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "self-test":
        print(json.dumps(self_test(), indent=2)); return
    p = Parameters(args.q, args.T)
    if args.command == "embed":
        host, w = read_rgb(args.host), read_watermark(args.watermark, args.size)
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
