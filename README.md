# Road-object detection, distance estimation, and tracking

This project detects traffic cones, road barriers, and stop signs in images, recorded video, and live webcam feeds. It estimates how far detected objects are from the camera and tracks their motion relative to the robot across video frames. The tracking demo uses the lightweight YOLO11n model.

[Watch the annotated tracking demo](https://drive.google.com/file/d/1U8G02elD79r8sKKfBul_2nKzXCDdQtmc/view?usp=sharing)

- **Object tracking** preserves IDs across frames and can use optical flow to carry a box through brief missed detections.
- **Robot-relative geometry** estimates right and forward position in metres. A ground-plane homography provides a bird’s-eye view for cones and barriers.
- **Motion telemetry** records timestamped positions and adds velocity and acceleration once a track has enough observations. The preview and annotated MP4 show track IDs and forward distance.
- **Measured performance** compares YOLO11s accuracy with YOLO11n throughput on CPU and GPU. The full YOLO11n pipeline processed the 30 FPS driving clip at 54.2 FPS in the final CPU recording run. [Detection benchmarks](results/report.md) · [Tracking validation](results/tracking-validation.md)

The demo uses an example camera calibration. Metric estimates on a physical robot require measurements from its camera and mounting.

```mermaid
flowchart TD
    A["Image, video, or webcam"] --> B["YOLO detector"]
    B -->|"Single-frame inference"| C["Camera depth and annotated image"]
    B -->|"Video tracking"| D["Persistent IDs and optical-flow recovery"]
    D --> E["Robot-relative position and bird’s-eye view"]
    F["Camera calibration"] --> E
    E --> G["Timestamped velocity and acceleration"]
    G --> H["Live preview, annotated MP4, and JSONL telemetry"]
```

## Setup

Use 64-bit Python 3.12 or 3.14. The commands below use PowerShell. On Windows with an NVIDIA driver compatible with CUDA 12.8, install PyTorch from its CUDA wheel index. For a CPU-only machine, use PyTorch's CPU index and pass `--device cpu` to training and evaluation and `--devices cpu` to benchmarking.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s tests -v
```

## Dataset

| Source | Contribution | Split |
| --- | --- | --- |
| BDD100K work-zone frames re-annotated by ROADWork | Cones and barriers | Stable filename hash, one keyframe per BDD video ID |
| ROADWork scene data | Additional cones, barriers and barricades | Official GPS train pool, with capture groups overlapping the official validation pool excluded. The validation pool is divided by capture group into validation and test. |
| COCO 2017 | Images with labeled stop signs | Subset of official train for training. Official validation is divided into validation and test by stable image-ID hash. |

`Barrier` includes the publishers' `Barrier` and `Barricade` classes. Fences, drums and generic traffic signs are excluded from the target taxonomy. The component datasets cover different label subsets, so an incidental target outside a source's annotation vocabulary may be unlabeled. In particular, stop-sign AP reflects the selected COCO examples and may underestimate the difficulty of small signs in dashcam imagery.

Download the source data and build the YOLO dataset from the repository root. The preparation script fetches individual ROADWork images via HTTPS byte ranges, so the full scene-image archive is unnecessary. It writes a source manifest, exact image hashes, per-class counts and the YOLO data configuration. Re-running requires a new output directory if one already exists.

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
$roadwork = 'https://huggingface.co/datasets/anuragxel/roadwork-dataset/resolve/main'
curl.exe -fL "$roadwork/discovered_images.zip" -o data/raw/discovered_images.zip
curl.exe -fL "$roadwork/annotations.zip" -o data/raw/roadwork_annotations.zip
Set-Content -Encoding ascii data/raw/bdd-members.txt 'roadwork_discovered_subsets/bdd100k/annotations/instances_default.json'
& $py scripts/fetch_samples.py --archive discovered_subsets_with_annotations.zip --members data/raw/bdd-members.txt --output data/raw/bdd-labels
curl.exe -fL 'https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip' -o data/raw/coco2017labels.zip
curl.exe -fL 'https://huggingface.co/datasets/merve/coco/resolve/main/annotations/instances_val2017.json' -o data/raw/instances_val2017.json
& $py -m scripts.build_experiment
```

The builder also accepts the official `annotations_trainval2017.zip` as `data/raw/coco_annotations.zip`, or extracted `instances_train2017.json` and `instances_val2017.json`. It gives the compact archive precedence for COCO training when available. The image selection can differ between the two training annotation formats. [Official COCO download](https://cocodataset.org/#download)

To prepare a different reviewed collection, use `main.py prepare --manifest ... --output ...`. The CSV fields are `source,image,group,split,width,height,class,x1,y1,x2,y2`. Use one row per box, coordinates in original pixels, and image paths relative to the CSV. For a reviewed background image, supply one row with an empty class and empty coordinates.

BDD100K is © The Regents of the University of California. Its data license and ROADWork's license apply to their respective assets. COCO image rights are recorded per image in the original metadata. The project keeps dataset images outside Git. [BDD100K paper and toolkit](https://github.com/bdd100k/bdd100k) · [BDD100K data license](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst) · [ROADWork release](https://github.com/anuragxel/roadwork-dataset) · [COCO](https://cocodataset.org/)

The experiment contains 997 source images, with 756 for training, 112 for validation and 129 for testing. See [dataset counts](results/dataset.json) for source breakdowns and box counts after duplicate removal.

## Train, evaluate and measure FPS

These are the full-run defaults. For a short verification run, pass the same smaller `--imgsz` and `--epochs` to both training commands and use that image size for evaluation, benchmarking and demos.

```powershell
& $py main.py train --model yolo11s.pt --data data/assignment/dataset.yaml --name small
& $py main.py train --model yolo11n.pt --data data/assignment/dataset.yaml --name nano
& $py main.py evaluate --weights runs/training/small/weights/best.pt --data data/assignment/dataset.yaml --output runs/evaluation/small/metrics.json
& $py main.py evaluate --weights runs/training/nano/weights/best.pt --data data/assignment/dataset.yaml --output runs/evaluation/nano/metrics.json
& $py main.py benchmark --weights runs/training/small/weights/best.pt runs/training/nano/weights/best.pt --images data/assignment/images/test --devices cpu 0 --output runs/benchmark.json
```

Training starts from same-family COCO-pretrained checkpoints and saves the best validation checkpoint for each size. Evaluation uses the separate test split and emits aggregate and per-class AP, precision, recall and diagnostic plots. Benchmarking uses the same decoded frames, square input size, batch size of one, FP32, matching NMS options, fixed CPU thread count and warm-up on each device. Reported FPS covers preprocessing, model forward, NMS, and making boxes available to host code. Image decoding, drawing, and output writing are outside the timed section. The comparison targets an x86 CPU and an NVIDIA laptop GPU.

### Windows GPU benchmarking with DirectML

This route runs the same exported ONNX model on the CPU and on a DirectX 12 adapter. Install the following packages in the same Python environment. Use the adapter index that corresponds to the intended GPU in the operating system's DXGI enumeration. Provider profiling verifies hardware execution before reporting GPU FPS.

```powershell
& $py -m pip install onnx==1.20.1 onnxruntime-directml==1.24.4
& $py main.py export --weights runs/training/small/weights/best.pt --imgsz 320
& $py main.py export --weights runs/training/nano/weights/best.pt --imgsz 320
& $py main.py benchmark-onnx --models runs/training/small/weights/best.onnx runs/training/nano/weights/best.onnx --images data/assignment/images/test --dml-adapter 0 --imgsz 320 --output runs/benchmark-onnx.json
```

The ONNX Runtime benchmark includes letterboxing, format conversion, synchronous execution and CPU NMS. DirectML uses FP32 and can execute groups of ONNX operators as fused partitions. [ONNX Runtime DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)

### Commands on the experiment laptop

On the experiment laptop, Windows Application Control blocked the CUDA PyTorch DLL. Training ran in CPU PyTorch and the GPU benchmark used DirectML. To use the installed workspace-local packages on that laptop, run the following from the project folder before using the commands above.

```powershell
$py = Join-Path $env:USERPROFILE 'AppData\Local\Python\pythoncore-3.14-64\python.exe'
$env:PYTHONPATH = ('.cpu-deps','.vision-tools','.onnx-tools','.deps' | Resolve-Path | Select-Object -ExpandProperty Path) -join ';'
$env:YOLO_CONFIG_DIR = (Resolve-Path .ultralytics).Path
$env:MPLCONFIGDIR = (Resolve-Path .ultralytics/matplotlib).Path
```

## Run inference and calibrate the camera

```powershell
& $py main.py infer --weights runs/training/nano/weights/best.pt --source data/assignment/images/test/c13dd7ff601442c7b6fc.jpg --output runs/example-cone.jpg --json runs/example-cone.json --imgsz 320
& $py main.py infer --weights runs/training/nano/weights/best.pt --source path/to/clip.mp4 --output runs/demo.mp4 --imgsz 320
& $py main.py calibrate --object-height 0.75 --distance 1.5 --box-height 400 --frame-height 720
```

Use `--source 0 --max-frames 300` for a webcam recording. Video output uses MP4 without audio. JSON contains class name, confidence, original-frame pixel coordinates and an estimated depth in metres when available.

The pinhole model gives optical-axis depth `Z ≈ f_y × H / h`, where `f_y` is vertical focal length in pixels, `H` is assumed physical height in metres and `h` is the box height in original-frame pixels. The stop-sign dimension refers to the sign face above the pole. With an 800 px focal length and a 0.75 m cone in a 400 px box, the estimated depth is 1.50 m.

The example profile in [configs/camera.json](configs/camera.json) assumes 800 px at a reference height of 720 px. Transfer the calibration command's output into your camera profile, set measured object heights, and pass it via `--camera`. Scaling the focal length by frame height assumes the same full field of view and proportional image resizing. Crop, zoom, lens distortion, occlusion, object tilt and size variation can affect the estimate. Top- or bottom-clipped and very small boxes report `N/A`. Use a camera and measured targets to validate depth error before using estimates in a navigation system.

## Track objects and estimate robot-relative motion

The `track` command reuses either trained detector. It assigns persistent IDs with two-stage, same-class IoU matching. It predicts each track's next image-space box, matches high-confidence detections first, then gives recent unmatched tracks a second pass with weaker detections. Strong detections can retain an ID across a short gap of up to 0.6 seconds when association succeeds. Sparse Lucas–Kanade optical flow can carry a box for up to 0.18 seconds during a missed detection. It checks that features can be tracked forward and backward and marks these boxes as flow estimates. Flow estimates supply no velocity or acceleration samples. [ByteTrack paper](https://arxiv.org/abs/2110.06864) · [OpenCV optical flow](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html)

```powershell
New-Item -ItemType Directory -Force runs/tracking | Out-Null
curl.exe -fL 'https://www.cs.cmu.edu/~roadwork/static/videos/charlotte.mp4' -o runs/tracking/roadwork-charlotte.mp4
& $py main.py track --weights runs/training/nano/weights/best.onnx --source runs/tracking/roadwork-charlotte.mp4 --robot-camera configs/robot_camera.example.json --threads 2 --birdseye --output runs/tracking/charlotte-demo.mp4 --telemetry runs/tracking/charlotte-demo.jsonl --summary runs/tracking/charlotte-demo-summary.json
```

The command uses the existing fixed-shape ONNX export on the CPU. Use `--dml-adapter 0` with ONNX Runtime DirectML for the laptop's RTX 3050, or pass the `best.pt` checkpoint for PyTorch inference. The ONNX path requires ONNX Runtime and an image size that matches the export.

For the webcam, use `--source 0 --show` with your measured `--robot-camera` and `--camera` profiles. Press **Q** or **Esc** to close the preview. `--max-frames` bounds a headless webcam run. `--no-flow` disables fallback flow and `--birdseye` appends a warped view when ground anchors are configured. The source camera and calibration must use the same field of view and aspect ratio. The example is a 16:9 demonstration profile with assumed parameters.

### Calibrate for your robot

1. Use an undistorted camera view. Set the reference resolution, horizontal focal length and principal point in a copy of [the robot profile](configs/robot_camera.example.json). Set the vertical focal length and matching reference height in your [camera profile](configs/camera.json).
2. Enter the camera origin relative to the robot in metres, ordered **right, down, forward**. Enter the proper 3 × 3 rotation that maps vectors from camera axes to robot axes in the same order. A camera above the origin has a negative down coordinate.
3. Mark four well-spaced points on flat ground. Enter their image pixels and their measured robot-relative `[right, forward]` coordinates in corresponding cyclic order. For cones and barriers, the homography projects the bottom-center of a visible box inside this region. Stop signs and eligible boxes outside the region use pinhole depth and the mounting transform. Verify both methods with independently measured targets before interpreting metric motion on the robot.

Each telemetry line contains one frame, its timestamp source and its tracks. Position, velocity, and acceleration vectors are ordered **right, forward** in metres, m/s, and m/s². Negative forward velocity means the object is getting closer along the forward axis. The short position and velocity fit uses up to 0.8 seconds of recent observations. Acceleration uses up to two seconds and requires at least 12 samples spanning 1.2 seconds. The fit restarts on a measuring-method change or long gap. Video uses presentation timestamps when available, with a frame-rate fallback. Live timestamps use frame receipt time. Motion is relative to the robot's moving frame and includes the effects of robot motion. Estimating world-frame object motion needs synchronized robot odometry.

The summary reports tracking throughput and processing p95, excluding the first frame. With preview enabled, it also reports the time from starting capture read through the preview event cycle. This measures software latency and excludes sensor exposure and physical screen scanout.

See [tracking validation](results/tracking-validation.md) for full-pipeline timings, video checks, and the controlled motion test.

### Stereo geometry

For synchronized, calibrated, rectified stereo, a scene point at depth `Z` projects to `x_left = fX/Z` and `x_right = f(X - B)/Z` after subtracting the principal points. Their disparity is `d = x_left - x_right = fB/Z`, so `Z = fB/d`, with focal length in pixels and baseline in metres. The implemented video workflow uses one camera.

## Experiment results

The [results report](results/report.md) includes held-out detection metrics, CPU and GPU FPS, latency, model sizes, and the accuracy and speed trade-off. The experiment workspace contains both trained checkpoints, both ONNX exports, evaluation plots, and annotated sample images under `runs/`. The [demo metadata](results/demo.json) identifies the exact test frames and predictions.

## Contact

- Name — Varshenee Thiruvenkatam
- Email — varshenee01@gmail.com
- Phone — 8076910021
