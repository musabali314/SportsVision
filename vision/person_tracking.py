"""Track people with BoT-SORT. Start fresh IDs when the image changes abruptly."""

import json
import sys
from pathlib import Path


def run(config):
    import torch
    import cv2
    import ultralytics
    from ultralytics import YOLO
    import yaml
    from .video import frames

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    default = Path(ultralytics.__file__).parent / "cfg/trackers/botsort.yaml"
    options = yaml.safe_load(default.read_text(encoding="utf8"))
    options.update(gmc_method="sparseOptFlow", with_reid=False)
    work = Path(config["work"])
    tracker = work / "botsort.yaml"
    tracker.write_text(yaml.safe_dump(options), encoding="utf8")
    model = YOLO(config["person"])
    if model.names.get(0) != "person":
        raise ValueError("The person detector must use COCO classes.")
    rows = []
    previous = None
    offset = 0
    highest = 0
    for i, image in enumerate(frames(config["input"], config["limit"])):
        tiny = cv2.resize(image, (80, 45))
        delta = 0
        if previous is not None:
            delta = float(cv2.absdiff(previous, tiny).mean() / 255)
        previous = tiny
        if delta > 0.18:
            offset = highest
            for instance in getattr(model.predictor, "trackers", []):
                instance.reset()
        result = model.track(
            image,
            tracker=str(tracker),
            persist=True,
            classes=[0],
            imgsz=640,
            conf=0.10,
            iou=0.70,
            device="cpu",
            verbose=False,
            save=False,
        )[0]
        people = []
        boxes = result.boxes
        if boxes.id is not None:
            for key, box in zip(boxes.id.int().tolist(), boxes.xyxy.tolist()):
                ident = offset + key
                highest = max(highest, ident)
                people.append([ident, box])
        rows.append(
            dict(
                people=people, delta=delta, height=image.shape[0], width=image.shape[1]
            )
        )
        if i % 250 == 249:
            print("People", i + 1, flush=True)
    (work / "people.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text(encoding="utf8")))
