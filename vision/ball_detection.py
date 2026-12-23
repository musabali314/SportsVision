"""Run the specialist in its own process so ONNX and PyTorch stay isolated."""

import json
import sys
from pathlib import Path


def detect(net, frame, x0, y0):
    import numpy as np
    import cv2

    h, w = frame.shape[:2]
    height, width_input = net.get_inputs()[0].shape[2:]
    scale = min(height / h, width_input / w)
    width = round(w * scale)
    height_new = round(h * scale)
    left = (width_input - width) // 2
    top = (height - height_new) // 2
    canvas = np.full((height, width_input, 3), 114, np.uint8)
    patch = cv2.resize(frame, (width, height_new))
    canvas[top : top + height_new, left : left + width] = patch
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    x /= 255
    raw = net.run(None, {net.get_inputs()[0].name: x})[0][0]
    items = []
    if raw.shape[0] not in (5, 84):
        raise ValueError("Expected a YOLO11 detection graph without embedded NMS.")
    channel = 4
    if raw.shape[0] == 84:
        channel += 32
    for i in np.flatnonzero(raw[channel] >= 0.025):
        cx, cy, bw, bh = map(float, raw[:4, i])
        score = float(raw[channel, i])
        cx = (cx - left) / scale
        cy = (cy - top) / scale
        if 0 <= cx < w and 0 <= cy < h:
            items.append([cx + x0, cy + y0, bw / scale, bh / scale, score])
    return items


def suppress(items):
    import cv2, numpy as np

    if not items:
        return []
    rects = []
    scores = []
    for x, y, w, h, p in items:
        rects.append([x - w / 2, y - h / 2, w, h])
        scores.append(p)
    indices = cv2.dnn.NMSBoxes(rects, scores, 0.0, 0.4)
    best = []
    for i in np.asarray(indices).ravel()[:10]:
        best.append(items[int(i)])
    return best


def specialist(job):
    if job["runtime"]:
        sys.path.insert(0, job["runtime"])
    import onnxruntime as ort
    from .video import frames

    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = 4
    providers = ["CPUExecutionProvider"]
    if not job["cpu"] and "DmlExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "DmlExecutionProvider")
    net = ort.InferenceSession(job["ball"], sess_options=opts, providers=providers)
    print("Ball model:", net.get_providers(), flush=True)
    for frame in frames(job["input"], job["limit"]):
        boxes = detect(net, frame, 0, 0)
        if job["tiles"]:
            h, w = frame.shape[:2]
            cw = round(w * 0.56)
            ch = round(h * 0.56)
            for left in (0, w - cw):
                for top in (0, h - ch):
                    patch = frame[top : top + ch, left : left + cw]
                    boxes.extend(detect(net, patch, left, top))
        yield suppress(boxes)


def generic(job):
    import torch
    from ultralytics import YOLO
    from .video import frames

    torch.set_num_threads(4)
    model = YOLO(job["person"])
    if model.names.get(32) != "sports ball":
        raise ValueError("Generic mode needs COCO sports ball class 32.")
    for image in frames(job["input"], job["limit"]):
        result = model.predict(
            image,
            classes=[32],
            conf=0.04,
            imgsz=1280,
            device="cpu",
            max_det=10,
            verbose=False,
            save=False,
        )[0]
        boxes = []
        for box, score in zip(result.boxes.xywh.tolist(), result.boxes.conf.tolist()):
            boxes.append(box + [score])
        yield boxes


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    detector = specialist if job["ball"] else generic
    rows = []
    for i, candidates in enumerate(detector(job), 1):
        rows.append(candidates)
        if i % 250 == 0:
            print("Ball", i, flush=True)
    path = Path(job["work"]) / "ball.json"
    path.write_text(json.dumps(rows, allow_nan=False))
