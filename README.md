# SportsVision

**Offline football video analysis using deep learning, multi-object tracking and temporal ball localisation.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-computer%20vision-5C3EE8) ![YOLO11](https://img.shields.io/badge/YOLO11-object%20detection-blue) ![ONNX](https://img.shields.io/badge/ONNX-inference-005CED)

## Demo

![SportsVision annotated football replay](outputs/demo.gif)

## Overview

SportsVision converts a single-camera football broadcast clip into an annotated replay, combining a pretrained person detector with a custom-trained football detector. The pipeline maintains temporary player identities, separates dominant jersey groups and reconstructs a plausible ball trajectory across frames. Processing runs locally without a cloud service or a dedicated server.

## Key features

- **Person detection and tracking:** YOLO11n and BoT-SORT with optical-flow camera motion compensation.
- **Team classification:** unsupervised clustering of upper-torso colour descriptors, aggregated across tracks.
- **Official identification:** colour-based heuristics for possible yellow-shirted officials, with uncertain identities retained rather than forced into a team.
- **Specialist ball detection:** fine-tuned YOLO11n exported to ONNX for deployment, with DirectML acceleration when available and CPU fallback.
- **Temporal ball tracking:** shot-aware dynamic programming, outlier rejection and conservative interpolation of short gaps.
- **Video export:** annotated H.264 replay with team indicators, ball markers and optional track IDs.

## System architecture

```mermaid
flowchart TD
    A[Input football video] --> B[YOLO11n person detection]
    A --> C[Fine-tuned YOLO11n ball detection]
    B --> D[BoT-SORT tracking]
    D --> E[Turf filtering and jersey clustering]
    E --> F[Team and possible official assignment]
    C --> G[Ball candidate filtering]
    G --> H[Temporal path optimisation]
    H --> I[Outlier rejection and short-gap interpolation]
    F --> J[Annotated replay]
    I --> J
```

The person and ball inference workers run separately to avoid loading PyTorch and ONNX Runtime into the same worker process.

## Technical methodology

### Person tracking

YOLO11n detects people using its pretrained COCO person class. BoT-SORT associates detections over time using motion prediction and data association, with sparse optical flow for camera motion compensation. The deployed configuration disables appearance-based ReID and resets tracks on abrupt image changes. Track IDs are clip-local, not player names or jersey numbers.

### Unsupervised team classification

Upper-torso crops are converted to HSV and CIELAB colour spaces. Grass-like pixels are suppressed when sufficient foreground remains. Robust colour statistics form a four-dimensional descriptor:

$$
\mathbf{z}=[0.52\,\operatorname{median}(L),\;\operatorname{median}(a),\;\operatorname{median}(b),\;0.26\,P_{80}(L)]^T.
$$

Two dominant kit clusters are estimated using iterative nearest-centre assignment and median updates. For a descriptor, distances to the two centres give a signed team score:

$$
m=\frac{d_B-d_A}{d_A+d_B+\epsilon}.
$$

Evidence is aggregated across each track; ambiguous or distant samples are rejected. This does not require fine-tuning the person detector or training a referee classifier.

### Football detection and temporal localisation

A one-class YOLO11n specialist is fine-tuned on authorised SoccerNet Game State Reconstruction data. The trained detector is exported to ONNX. Candidate detections are mapped to image coordinates and duplicate boxes are removed.

Rather than selecting the highest-confidence detection independently in every frame, the tracker optimises a sequence of candidates within each camera shot. For candidate confidence $p$, the observation score is

$$
s(p)=\log\left(\frac{p(1-\tau)}{\tau(1-p)}\right),\qquad \tau=0.08.
$$

The transition score between observed candidates at positions $\mathbf{x}_{t-1}$ and $\mathbf{x}_t$ penalises large displacements:

$$
g=-0.4\log\left(1+\frac{\|\mathbf{x}_t-\mathbf{x}_{t-1}\|_2^2}{u^2}\right),\qquad u=35H/1080,
$$

where $H$ is the image height in pixels. Dynamic programming maximises the accumulated observation and transition scores, including a missing-detection state and an entry penalty. Short, supported gaps of at most three frames and 0.13 seconds may be interpolated; interpolation never crosses a detected cut.

## Performance

The specialist full-frame ball pipeline was evaluated during development on 12,175 scored samples. These are recorded development results, not a fresh benchmark of the packaged application.

| Metric | Result |
| --- | ---: |
| Ball tracking F1 | **81.33%** |
| Recall within 5 px | 58.38% |
| Recall within 10 px | 67.72% |
| Recall within 20 px | 73.47% |
| Hit per output | 91.07% |
| Tiny-ball recall within 20 px | 42.63% |
| Median localisation error | 2.13 px |
| 90th percentile localisation error | 17.05 px |

These metrics describe ball localisation under the original evaluation protocol, not person identity accuracy or generalisation to arbitrary matches. Unknown and missing observations remain important limitations.

## Installation

Use a Python environment with Tk, PyTorch and the dependencies in `requirements.txt`. From the cloned repository root:

```powershell
python -m pip install -r requirements.txt
```

For specialist inference, install ONNX Runtime if it is not already available:

```powershell
python -m pip install onnxruntime
```

On compatible Windows hardware, an existing DirectML runtime can be used instead. Avoid installing competing ONNX Runtime distributions in the same environment.

### Model files

| Local file | Purpose |
| --- | --- |
| `models/yolo11n.pt` | Pretrained COCO person detector; also supports generic ball fallback |
| `models/football.onnx` | Custom football detector |
| `models/tracker.json` | Optional tuned configuration for the original five-view release |

Use trusted local weights. If the generic weights are absent, Ultralytics can download them on first use. The specialist weights are not assumed to be publicly distributed; without them the application can use the generic sports-ball detector, with reduced small-ball performance. The original PyTorch training checkpoint is not required for ONNX inference.

## Usage

Launch the file picker:

```powershell
python sportsvision.py
```

Or provide a video directly:

```powershell
python sportsvision.py "C:\Videos\match.mp4" --seconds 10 --ids
```

Force CPU specialist inference or use the generic fallback:

```powershell
python sportsvision.py "C:\Videos\match.mp4" --ball "models\football.onnx" --cpu
python sportsvision.py "C:\Videos\match.mp4" --generic
```

The application saves an annotated `*_tracked.mp4` under `outputs/`. Use original, unannotated, wide-angle football footage for best results.

| Replay marker | Meaning |
| --- | --- |
| Cyan / coral | Estimated kit groups |
| Grey | Uncertain kit group, potentially including goalkeepers |
| Green | Possible yellow-shirted official |
| Solid gold marker | Selected ball observation |
| Hollow gold ring | Short interpolated ball position |
| No ball marker | No reliable ball position |

## Optional training

Training is separate from replay generation. With authorised SoccerNet data organised into `train` and `valid` sequences containing `Labels-GameState.json` and `img1`:

```powershell
python -m pip install -r training/requirements.txt
python -m training.train_ball --data "D:\data\SN-GSR-2027"
```

The training utility converts ball annotations to YOLO format and fine-tunes YOLO11n at 1920 resolution with rectangular batches, frozen early layers and light augmentation. It exports the selected checkpoint to ONNX. Its sampling procedure is simplified relative to the original development experiments.

## Repository structure

```text
SportsVision/
├── sportsvision.py        # Application entry point
├── vision/
│   ├── person_tracking.py # YOLO and BoT-SORT
│   ├── ball_detection.py  # Specialist inference
│   ├── ball_tracking.py   # Temporal path selection
│   ├── field.py           # Turf filtering
│   ├── kits.py            # Jersey descriptors and clustering
│   ├── video.py           # Video decoding
│   └── render.py          # Replay rendering and encoding
├── training/              # Dataset preparation and fine-tuning
├── tests/                 # Offline pipeline checks
├── models/                # Local model files
├── outputs/
│   └── demo.gif           # Example annotated replay
├── requirements.txt
└── README.md
```

Run the offline tests with:

```powershell
python -m unittest discover -s tests
```

## Limitations

SportsVision is an offline, image-plane replay pipeline, not a real-time or metric pitch-tracking system. Similar kits, occlusion, distant footballs, close-ups and rapid camera movement can degrade performance. Official identification is heuristic; goalkeeper affiliation, possession, pass events and metric pitch coordinates are not inferred by this release. Interpolated ball positions are estimates, not detections.

## Acknowledgements and data usage

Built using [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [BoT-SORT](https://github.com/NirAharon/BoT-SORT), [OpenCV](https://opencv.org/), [ONNX Runtime](https://onnxruntime.ai/) and [SoccerNet](https://www.soccer-net.org/). Dataset footage, derived assets and model weights are subject to their applicable usage and redistribution terms. Obtain the required permissions before publishing them.
