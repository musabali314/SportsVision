"""Decode in order. Each pass retains only one frame at a time."""

import cv2
import math


def inspect_video(path):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        ok, im = cap.read()
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot read this video. Try a constant-rate H.264 MP4.")
        return im.shape[1], im.shape[0], fps
    finally:
        cap.release()


def frames(path, limit=None):
    cap = cv2.VideoCapture(str(path))
    try:
        i = 0
        while limit is None or i < limit:
            ok, im = cap.read()
            if not ok:
                break
            yield im
            i += 1
        if not i:
            raise ValueError("No readable frames")
    finally:
        cap.release()
