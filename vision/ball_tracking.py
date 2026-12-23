"""Choose one plausible ball path per camera shot, with a missing state."""

import math
import numpy as np

CUT = 0.18
ACCEPT = 0.08
ENTRY = 0.85
MOVE = 0.4


def proposals(row):
    points = []
    for x, y, w, h, p in row["both"]:
        p = min(0.999999, max(p, 0.000001))
        odds = p * (1 - ACCEPT) / (ACCEPT * (1 - p))
        points.append((x, y, p, "observed", math.log(odds)))
    return points


def track(rows):
    path = [None] * len(rows)
    cuts = [0]
    for i, row in enumerate(rows):
        if i > 0 and row["delta"] > CUT:
            cuts.append(i)
    cuts.append(len(rows))
    for start, stop in zip(cuts, cuts[1:]):
        scores = np.zeros(1)
        previous = []
        history = []
        for row in rows[start:stop]:
            current = proposals(row)
            costs = np.zeros((len(previous) + 1, len(current) + 1))
            costs[0, 1:] = -ENTRY
            if previous and current:
                a = np.array([p[:2] for p in previous])
                b = np.array([p[:2] for p in current])
                delta = a[:, None] - b
                unit = 35 * row["height"] / 1080
                distance = (delta**2).sum(2) / unit**2
                costs[1:, 1:] = -MOVE * np.log1p(distance)
            costs += scores[:, None]
            parents = costs.argmax(0)
            history.append((current, parents))
            scores = costs.max(0)
            scores[1:] += [p[4] for p in current]
            previous = current
        choice = int(scores.argmax())
        for i in reversed(range(start, stop)):
            points, parents = history[i - start]
            if choice:
                path[i] = points[choice - 1]
            choice = int(parents[choice])
    return path


def bridge(path, rows, fps):
    filled = path.copy()
    available = [i for i, p in enumerate(path) if p is not None]
    for a, b in zip(available, available[1:]):
        gap = b - a - 1
        if gap < 1 or gap > 3 or gap / fps > 0.13:
            continue
        left = path[a]
        right = path[b]
        if min(left[4], right[4]) < 0:
            continue
        if any(row["delta"] > CUT for row in rows[a + 1 : b + 1]):
            continue
        limit = min(125, 50 * (b - a)) * rows[a]["height"] / 1080
        if math.dist(left[:2], right[:2]) > limit:
            continue
        for t in range(a + 1, b):
            u = (t - a) / (b - a)
            x = left[0] + u * (right[0] - left[0])
            y = left[1] + u * (right[1] - left[1])
            filled[t] = (x, y, None, "estimated", None)
    return filled


def remove_spikes(path, rows, fps):
    out = path.copy()
    for i in range(1, len(path) - 1):
        a, b, c = path[i - 1 : i + 2]
        if a is None or b is None or c is None:
            continue
        if max(rows[i]["delta"], rows[i + 1]["delta"]) > 0.18:
            continue
        step = rows[i]["width"] * 0.055 * 25 / fps
        start, mid, end = [np.array(p[:2]) for p in (a, b, c)]
        if (
            np.linalg.norm(start - end) < step
            and np.linalg.norm(mid - start) > step * 1.6
            and np.linalg.norm(mid - end) > step * 1.6
        ):
            out[i] = None
    return out


def follow(rows, fps):
    selected = track(rows)
    clean = remove_spikes(selected, rows, fps)
    return bridge(clean, rows, fps)
