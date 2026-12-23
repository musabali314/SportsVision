Optional local files

- yolo11n.pt for people and the fallback ball detector
- football.onnx for the specialist detector, static float32 NCHW input and raw [1,5,N] output
- tracker.json from the original release if it uses five views

Keep weights out of Git. Use only trusted local checkpoints.
