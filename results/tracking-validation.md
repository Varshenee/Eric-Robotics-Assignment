# Tracking validation

The existing YOLO11n checkpoint and ONNX export were reused. Their checksums match the original training artifacts.

## Driving video

The ROADWork Charlotte clip contains 534 frames at 30 FPS. The CPU run wrote and decoded back all 534 annotated frames and recorded one timestamped telemetry row per frame. It produced tracks for cones, barriers, and stop signs, with 62 optical-flow observations, 746 velocity estimates, and 306 acceleration estimates. These are output counts. The clip has no robot calibration or track-identity ground truth for scoring. [ROADWork Charlotte source clip](https://www.cs.cmu.edu/~roadwork/static/videos/charlotte.mp4)

| Checked path | Frames | Pipeline FPS | Processing p95 |
| --- | ---: | ---: | ---: |
| ONNX CPU, bird’s-eye view, MP4 and telemetry | 534 | 54.2 | 19.7 ms |
| ONNX CPU, on-screen preview | 180 | 56.4 | 31.3 ms |
| ONNX DirectML, bird’s-eye view, MP4 and telemetry | 534 | 16.5 | 89.1 ms |

The CPU was an Intel Core i5-13450HX with two configured threads. DirectML ran on the RTX 3050. The preview test measured 31.8 ms p95 from beginning a video read through the display event cycle. It excludes camera exposure and screen scanout. The table records individual runs under varying host load, so it does not establish a controlled CPU-to-GPU speed ratio or a guaranteed deployment frame rate.

## Controlled motion

A 60-frame, 20 FPS fixture warped BDD100K image `15f45d14-e1f2be2b.jpg` so its largest labeled cone followed a known projected trajectory. The reference moved right at 0.24 m/s, with forward velocity starting at −0.90 m/s and forward acceleration of +0.24 m/s². The detector and tracker retained one ID for that cone over all 60 frames. The ONNX CPU run produced these mean absolute errors.

| Estimate | Samples | Right | Forward |
| --- | ---: | ---: | ---: |
| Position | 60 | 0.09 m | 0.14 m |
| Velocity | 56 | 0.18 m/s | 0.37 m/s |
| Acceleration | 36 | 0.20 m/s² | 0.38 m/s² |

The fixture tests the geometry and estimator under known image motion. The acceleration error shows the effect of detection jitter even in that controlled case. The driving clip used the example camera profile, so field calibration and measured robot-motion validation remain necessary.

All ten unit tests passed. The original PyTorch image inference command and the PyTorch tracking path also passed smoke tests.
