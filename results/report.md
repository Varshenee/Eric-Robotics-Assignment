# Detection and edge benchmark results

Both models started from official COCO-pretrained checkpoints and fine-tuned for seven epochs at a 320 px input size with batch size eight and seed 42. Training used the Intel Core i5-13450HX and eight PyTorch threads. Each exported checkpoint was selected using the validation split. The test split contained 129 images and 377 unique target boxes. [Dataset counts](dataset.json)

## Accuracy on the held-out split

| Model | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11s baseline | 0.761 | 0.371 | 0.430 | 0.286 |
| YOLO11n lightweight | 0.539 | 0.345 | 0.349 | 0.237 |

| Class | YOLO11s AP@50 | YOLO11n AP@50 | Test boxes |
| --- | ---: | ---: | ---: |
| Cone | 0.329 | 0.207 | 182 |
| Barrier | 0.329 | 0.260 | 151 |
| Stop sign | 0.632 | 0.581 | 44 |

The small model gained 8.1 percentage points in mAP@50. Recall was below 0.38 for both detectors in the Ultralytics summary, with particularly low AP for cones and barriers. Stop-sign AP is based on the COCO portion of the test split. BDD100K and ROADWork use a work-zone label taxonomy, and incidental targets outside each source's taxonomy can be unlabeled. [Small evaluation](small-evaluation.json) · [Nano evaluation](nano-evaluation.json) · [Small training log](small-training.csv) · [Nano training log](nano-training.csv)

## Inference speed and model size

The ONNX runs used the same FP32 graph on the Intel Core i5-13450HX CPU and on the NVIDIA GeForce RTX 3050 6GB Laptop GPU through DirectML. Timing used the same 24 decoded test images, batch size one, square 320 px input, four CPU threads, 15 warm-up iterations and 80 timed iterations per configuration. It covers preprocessing, inference, output transfer to host memory and NMS. Decoding, distance calculation and rendering are outside the timed interval.

| Model | ONNX size (MiB) | ONNX CPU FPS | CPU p95 (ms) | ONNX GPU FPS | GPU p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11s baseline | 36.02 | 51.3 | 22.6 | 205.1 | 5.8 |
| YOLO11n lightweight | 9.96 | 105.7 | 10.4 | 307.4 | 3.6 |

The nano export was 72% smaller, with 2.06× CPU throughput and 1.50× GPU throughput. PyTorch CPU throughput was 36.6 FPS for YOLO11s and 63.4 FPS for YOLO11n. DirectML profiling recorded execution on the RTX 3050 for both exports. The nano parity check covered three held-out frames and found a maximum CPU-to-GPU ONNX box difference of 0.00037 px and a maximum score difference of 0.00000072. [ONNX timings](benchmark-onnx.json) · [PyTorch timings](benchmark-pytorch.json) · [Nano parity check](nano-onnx-parity.json)

## Distance and demonstrations

Three held-out image examples show a cone at approximately 4.9 m, a barrier at 2.3 m and a stop sign at 1.2 m. The values use the example focal length and nominal class heights, with no measured scene distances available to calculate error. Image inference and video encoding were exercised through the same CLI. The video check used six frames generated from a held-out image and confirmed one cone distance per output frame. [Demo detections and source IDs](demo.json)

## Reproduce the measured run

Use the [dataset and setup instructions](../README.md) and run each model with `--device cpu --epochs 7 --imgsz 320 --batch 8 --threads 8 --seed 42`. Use separate run directories for repetitions. Evaluate each best checkpoint with `--device cpu --imgsz 320`, then export at 320 px and run the DirectML comparison described in the README. The checkpoints and exports reside under `runs/training/{small,nano}/weights` in the experiment workspace. [Model checksums](weights.sha256)
