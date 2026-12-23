"""Optional full-frame training. No training is needed to run sportsvision.py."""

import argparse
from pathlib import Path
import tempfile
import shutil
from .prepare import prepare

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--weights", default="yolo11n.pt")
    args = parser.parse_args()
    if min(args.epochs, args.stride) < 1:
        parser.error("Use a positive stride and epoch count.")
    target = ROOT / "models/football.onnx"
    if target.exists():
        parser.error("Move models/football.onnx to a safe location first.")
    from ultralytics import YOLO
    import onnx

    with tempfile.TemporaryDirectory() as tmp:
        data = prepare(args.data, Path(tmp), args.stride)
        model = YOLO(args.weights)
        model.train(
            data=str(data),
            project=str(ROOT / "runs"),
            name="football",
            epochs=args.epochs,
            imgsz=1920,
            rect=True,
            batch=2,
            patience=3,
            freeze=10,
            optimizer="AdamW",
            lr0=0.0003,
            weight_decay=0.001,
            warmup_epochs=1,
            mosaic=0,
            close_mosaic=0,
            mixup=0,
            translate=0.015,
            scale=0.10,
            hsv_h=0.015,
            hsv_s=0.4,
            hsv_v=0.35,
            fliplr=0.5,
            seed=417,
            device=args.device,
            workers=0,
            amp=False,
            plots=False,
        )
        best = YOLO(str(model.trainer.best))
        graph = best.export(
            format="onnx",
            imgsz=(1088, 1920),
            dynamic=False,
            simplify=False,
            nms=False,
            device="cpu",
            opset=17,
        )
        onnx.checker.check_model(str(graph))
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(graph, target)
        print("Saved", target)


if __name__ == "__main__":
    main()
