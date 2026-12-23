"""SportsVision | choose a football clip and produce one annotated video."""

import argparse
import json
import importlib.util
import shutil
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def choose_video():
    from tkinter import Tk, filedialog

    window = Tk()
    window.withdraw()
    try:
        return filedialog.askopenfilename(
            title="Choose a football clip",
            filetypes=[
                ("Video files", "*.mp4 *.mkv *.mov *.avi *.m4v *.webm"),
                ("All files", "*.*"),
            ],
        )
    finally:
        window.destroy()


def locate(relative):
    for base in [ROOT, ROOT.parent]:
        file = base / relative
        if file.is_file():
            return file
    return None


def settings(args, video, work):
    person = (
        args.person
        or locate("models/yolo11n.pt")
        or locate("yolo11n.pt")
        or locate("notebooks/yolo11n.pt")
    )
    if person and not person.is_file():
        raise FileNotFoundError(person)
    if person is None:
        print("Using the public YOLO11n weights. First use needs internet.")
    graph = (
        args.ball
        or locate("models/football.onnx")
        or locate("outputs/13_fullframe/release/football.onnx")
    )
    if args.generic:
        graph = None
    if graph and not graph.is_file():
        raise FileNotFoundError(graph)
    tiles = False
    if graph:
        meta = graph.with_name("tracker.json")
        if meta.is_file():
            tiles = json.loads(meta.read_text(encoding="utf-8-sig")).get("views") == 5
        print("Football model:", graph)
    else:
        print("Using generic sports-ball detection. Small balls may be missed.")
    runtime = None
    for folder in [ROOT, ROOT.parent]:
        candidate = folder / "models/pnl09" / ("dml24_" + sys.implementation.cache_tag)
        if (candidate / "onnxruntime").is_dir():
            runtime = str(candidate)
            break
    if graph and not runtime and importlib.util.find_spec("onnxruntime") is None:
        if args.ball:
            raise RuntimeError("Install onnxruntime for --ball or use --generic.")
        print("ONNX Runtime unavailable. Using the generic sports-ball detector.")
        graph = None
    return dict(
        input=str(video),
        work=str(work),
        person=str(person.resolve()) if person else "yolo11n.pt",
        ball=str(graph.resolve()) if graph else None,
        tiles=tiles,
        cpu=args.cpu,
        runtime=runtime,
    )


def worker(module, config, work):
    # Separate processes keep PyTorch and ONNX runtimes isolated on Windows.
    file = work / "settings.json"
    file.write_text(json.dumps(config), encoding="utf8")
    env = os.environ.copy()
    env["YOLO_CONFIG_DIR"] = str(work / "yolo")
    env["YOLO_AUTOINSTALL"] = "false"
    env["YOLO_VERBOSE"] = "False"
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(
        [sys.executable, "-u", "-m", "vision." + module, str(file)],
        cwd=work,
        env=env,
        check=True,
    )


def analyse(args, video, target):
    from vision.video import frames, inspect_video
    from vision.field import classify
    from vision.ball_tracking import follow
    from vision.render import export

    _, _, fps = inspect_video(video)
    with tempfile.TemporaryDirectory(prefix="sportsvision_") as tmp:
        work = Path(tmp)
        config = settings(args, video, work)
        config["limit"] = max(1, round(args.seconds * fps)) if args.seconds else None
        print("1/4  Tracking people", flush=True)
        worker("person_tracking", config, work)
        if config["person"] == "yolo11n.pt" and (work / "yolo11n.pt").is_file():
            local = ROOT / "models/yolo11n.pt"
            local.parent.mkdir(exist_ok=True)
            shutil.copyfile(work / "yolo11n.pt", local)
            config["person"] = str(local)
        print("2/4  Detecting ball", flush=True)
        worker("ball_detection", config, work)
        rows = json.loads((work / "people.json").read_text())
        balls = json.loads((work / "ball.json").read_text())
        if not rows or len(rows) != len(balls):
            raise RuntimeError("The video decoder returned inconsistent frame counts.")
        for row, items in zip(rows, balls):
            row["both"] = items
        print("3/4  Checking kits and ball movement", flush=True)
        names = classify(frames(video, len(rows)), rows)
        path = follow(rows, fps)
        print("4/4  Rendering video", flush=True)
        export(video, target, rows, path, names, fps, args.ids)
    print("Saved", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path)
    parser.add_argument("--seconds", type=float, help="Optional preview from the start")
    parser.add_argument(
        "--ids", action="store_true", help="Show temporary track numbers"
    )
    parser.add_argument("--cpu", action="store_true", help="Use CPU for ONNX")
    parser.add_argument("--person", type=Path, help="Local COCO YOLO model")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--ball", type=Path, help="Single-class YOLO11 ONNX graph")
    choice.add_argument(
        "--generic", action="store_true", help="Use the COCO model for both passes"
    )
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error("Preview length must be positive.")
    video = args.video or choose_video()
    if not video:
        return
    video = Path(video).resolve()
    if not video.is_file():
        parser.error("Video does not exist.")
    target = ROOT / "outputs" / (video.stem + "_tracked.mp4")
    i = 2
    while target.exists():
        target = target.with_name(f"{video.stem}_tracked_{i}.mp4")
        i += 1
    analyse(args, video, target)


if __name__ == "__main__":
    os.environ.pop("KMP_DUPLICATE_LIB_OK", None)
    os.environ.update(MKL_THREADING_LAYER="SEQUENTIAL", OMP_NUM_THREADS="4")
    main()
