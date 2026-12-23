"""Build full-frame YOLO labels in a temporary directory."""

import json
import shutil
from collections import defaultdict
from pathlib import Path


def normalise(box, width, height):
    left = max(0, box["x"])
    top = max(0, box["y"])
    right = min(width, box["x"] + box["w"])
    bottom = min(height, box["y"] + box["h"])
    if right <= left or bottom <= top:
        return None
    x = (left + right) / (2 * width)
    y = (top + bottom) / (2 * height)
    w = (right - left) / width
    h = (bottom - top) / height
    return f"0 {x:.8f} {y:.8f} {w:.8f} {h:.8f}"


def convert(label_file, destination, stride):
    doc = json.loads(label_file.read_text(encoding="utf-8-sig"))
    ball_ids = {str(c["id"]) for c in doc["categories"] if c["name"].lower() == "ball"}
    if not ball_ids:
        raise ValueError(f"No ball category in {label_file}")
    boxes = defaultdict(list)
    for a in doc["annotations"]:
        if str(a["category_id"]) in ball_ids:
            boxes[str(a["image_id"])].append(a.get("bbox_image"))
    source = label_file.parent / doc["info"].get("im_dir", "img1")
    images = sorted(doc["images"], key=lambda im: im["file_name"])
    total = 0
    positives = 0
    for im in images[::stride]:
        if not im.get("is_labeled", False):
            continue
        objects = boxes[str(im["image_id"])]
        lines = []
        for box in objects:
            if box:
                label = normalise(box, im["width"], im["height"])
                if label:
                    lines.append(label)
        if len(lines) != len(objects):
            continue
        name = Path(im["file_name"]).name
        path = destination / "images" / (label_file.parent.name + "_" + name)
        shutil.copyfile(source / name, path)
        file = destination / "labels" / (path.stem + ".txt")
        file.write_text("\n".join(lines), encoding="utf8")
        total += 1
        if lines:
            positives += 1
    return total, positives


def prepare(data, root, stride):
    seen = set()
    for split in ["train", "valid"]:
        files = sorted((data / split).glob("SNGS-*/Labels-GameState.json"))
        if not files:
            raise FileNotFoundError(f"Missing labelled sequences under {data/split}")
        dest = root / split
        (dest / "images").mkdir(parents=True)
        (dest / "labels").mkdir()
        count = positive = 0
        for file in files:
            if file.parent.name in seen:
                raise ValueError("Duplicate sequence across splits")
            seen.add(file.parent.name)
            n, p = convert(file, dest, stride)
            count += n
            positive += p
        print(split, count, "frames,", positive, "with a ball")
        if not positive:
            raise ValueError(f"No labelled footballs in {split}")
    config = root / "data.yaml"
    content = dict(
        path=root.resolve().as_posix(),
        train="train/images",
        val="valid/images",
        names=["football"],
    )
    config.write_text(json.dumps(content), encoding="utf8")
    return config
