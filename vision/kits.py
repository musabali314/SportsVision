"""Track-level uniform colours, estimated from the upper torso."""

from collections import defaultdict
import numpy as np
import cv2


def descriptor(im, box):
    x, y, r, b = box
    w, h = r - x, b - y
    if h < 24 or w < 9:
        return None
    patch = im[
        max(0, int(y + 0.17 * h)) : int(y + 0.49 * h),
        max(0, int(x + 0.23 * w)) : int(x + 0.77 * w),
    ]
    if patch.size < 75:
        return None
    H, S, V = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    keep = ~((H > 33) & (H < 88) & (S > 48))
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    pixels = lab[keep] if keep.mean() > 0.35 else lab.reshape(-1, 3)
    light, a, b = np.median(pixels, axis=0)
    return [0.52 * light, a, b, 0.26 * np.percentile(pixels[:, 0], 80)]


def kits(samples):
    grouped = defaultdict(list)
    for _, k, *v in samples:
        grouped[int(k)].append(v)
    pool = []
    for seq in grouped.values():
        if len(seq) >= 4:
            pool.extend(
                np.asarray(seq)[
                    np.linspace(0, len(seq) - 1, min(30, len(seq)), dtype=int)
                ]
            )
    if len(pool) < 8:
        return {}, 0.0
    X = np.array(pool)
    rng = np.random.default_rng(42)
    best = np.inf
    for _ in range(14):
        C = X[rng.choice(len(X), 2, replace=False)]
        for step in range(12):
            D = np.linalg.norm(X[:, None] - C, axis=2)
            z = D.argmin(1)
            if min(np.bincount(z, minlength=2)) < 0.1 * len(X):
                break
            C = np.array([np.median(X[z == i], axis=0) for i in range(2)])
        D = np.linalg.norm(X[:, None] - C, axis=2)
        if min(np.bincount(D.argmin(1), minlength=2)) < 0.1 * len(X):
            continue
        loss = np.mean(np.minimum(D.min(1), 30))
        if loss < best:
            centers, best = C.copy(), loss
    if not np.isfinite(best):
        return {}, 0.0
    centers = centers[np.argsort(centers[:, 0])]
    sep = float(np.linalg.norm(centers[0] - centers[1]))
    if sep < 15:
        return {}, sep
    votes = {}
    for k, v in grouped.items():
        D = np.linalg.norm(np.asarray(v)[:, None] - centers, axis=2)
        margin = (D[:, 1] - D[:, 0]) / (D.sum(1) + 1e-6)
        margin[D.min(1) > max(18, min(36, 0.48 * sep))] = 0
        votes[k] = (float(margin.sum()), len(v))
    return votes, sep


def evidence(votes, parents):
    aggregate = defaultdict(lambda: [0.0, 0])
    for k, (s, n) in votes.items():
        key = parents.get(k, k)
        aggregate[key][0] += s
        aggregate[key][1] += n
    return {k: s / (n + 2) for k, (s, n) in aggregate.items() if n >= 3}


def team(k, scores):
    s = scores.get(k, 0)
    return "A" if s >= 0.24 else "B" if s <= -0.24 else "?"


def shirt(hsv, box):
    l, t, r, b = box
    w = r - l
    h = b - t
    crop = hsv[
        max(0, int(t + 0.2 * h)) : int(t + 0.49 * h),
        max(0, int(l + 0.22 * w)) : int(l + 0.78 * w),
    ]
    if crop.size < 18:
        return ""
    hue, s, v = cv2.split(crop)
    strong = (s > 95) & (v > 75)
    masks = {
        "Yellow": strong & (hue >= 18) & (hue <= 36),
        "Red": strong & ((hue <= 10) | (hue >= 168)),
        "Blue": strong & (hue >= 92) & (hue <= 137),
        "White": (s < 70) & (v > 155),
        "Dark": v < 74,
    }
    counts = {k: float(x.mean()) for k, x in masks.items()}
    winner = max(counts, key=counts.get)
    return winner if counts[winner] > 0.32 else ""
