"""Image-only turf gate and conservative role hints for wide broadcast shots."""

from collections import Counter, defaultdict
import numpy as np
import cv2
from .kits import descriptor, kits, shirt, team, evidence


def turf_limits(hsv):
    mask = cv2.inRange(hsv, (29, 36, 33), (90, 255, 255))
    strips = cv2.resize(mask, (32, 90), interpolation=cv2.INTER_AREA)
    limits = []
    for col in strips.T:
        rows = np.flatnonzero(col > 130)
        if len(rows) < 18:
            limits.append(None)
        else:
            scale = hsv.shape[0] / 90
            limits.append((rows[0] * scale, (rows[-1] + 1) * scale))
    return limits


def on_field(box, limits, width):
    l, t, r, b = box
    x = (l + r) / 2
    col = min(31, max(0, int(32 * x / width)))
    if limits[col] is None or b - t < 14 or b - t > width * 0.36:
        return False
    top, bottom = limits[col]
    return top - 4 <= b <= bottom + max(4, 0.045 * (b - t))


def classify(images, rows):
    samples = []
    votes = defaultdict(Counter)
    outside = set()
    count = 0
    for i, im in enumerate(images):
        count += 1
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        limits = turf_limits(hsv)
        for k, box in rows[i]["people"]:
            if not on_field(box, limits, im.shape[1]):
                outside.add((i, k))
                continue
            if i % 3:
                continue
            colour = shirt(hsv, box)
            if colour:
                votes[k][colour] += 1
            feature = descriptor(im, box)
            if feature is not None:
                samples.append([i, k, *feature])
    if count != len(rows):
        raise ValueError("Frame count changed during processing")
    weights, _ = kits(samples)
    scores = evidence(weights, {})
    labels = {}
    groups = {"A": Counter(), "B": Counter()}
    for key, counter in votes.items():
        colour, n = counter.most_common(1)[0]
        if n >= 2 and n >= sum(counter.values()) * 0.56:
            labels[key] = colour
            side = team(key, scores)
            if side in groups:
                groups[side][colour] += min(30, n)
    names = {}
    for side, counter in groups.items():
        if counter:
            colour, n = counter.most_common(1)[0]
            if n >= 10 and n > sum(counter.values()) * 0.55:
                names[side] = colour
    if names.get("A") == names.get("B"):
        names = {}
    for i, row in enumerate(rows):
        active = []
        excluded = []
        for k, box in row["people"]:
            if (i, k) in outside:
                excluded.append(box)
                continue
            role = team(k, scores)
            colour = labels.get(k)
            if colour == "Yellow" and len(names) == 2 and colour not in names.values():
                role = "official"
                excluded.append(box)
            elif colour and len(names) == 2 and colour not in names.values():
                role = "?"
            elif colour in names.values():
                role = next(side for side, label in names.items() if label == colour)
            if role == "?" and box[3] > 0.75 * row["height"]:
                excluded.append(box)
            active.append((k, box, role))
        row["active"] = active
        row["both"] = filter_ball(row["both"], active, excluded)
    return names


def filter_ball(candidates, active, excluded):
    kept = []
    for candidate in candidates:
        x, y = candidate[:2]
        near = False
        for l, t, r, b in excluded:
            margin = 0.85 * max(r - l, 0.31 * (b - t))
            if l - margin <= x <= r + margin and t + 0.23 * (b - t) <= y <= b + 0.13 * (
                b - t
            ):
                near = True
                break
        if near:
            duel = any(
                role in ("A", "B")
                and abs(x - (l + r) / 2) < r - l
                and abs(y - b) < 0.28 * (b - t)
                for _, (l, t, r, b), role in active
            )
            if not duel:
                continue
        kept.append(candidate)
    return kept
