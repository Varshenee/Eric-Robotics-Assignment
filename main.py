import argparse
import itertools
import json
from pathlib import Path

from perception.dataset import build_dataset, read_manifest
from perception.experiments import benchmark, evaluate, write_json
from perception.geometry import Camera, focal_pixels


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parser():
    root = argparse.ArgumentParser(description="Road-object detection and camera depth estimation")
    commands = root.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="merge reviewed box manifests into YOLO format")
    prepare.add_argument("--manifest", nargs="+", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--supplement-only", action="store_true", help="allow development data without BDD100K")

    train = commands.add_parser("train", help="fine-tune a pretrained YOLO detector")
    train.add_argument("--model", default="yolo11n.pt")
    train.add_argument("--data", required=True)
    train.add_argument("--epochs", type=positive_int, default=30)
    train.add_argument("--batch", type=positive_int, default=8)
    train.add_argument("--project", default="runs/training")
    train.add_argument("--name", required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="0")
    train.add_argument("--imgsz", type=positive_int, default=640)
    train.add_argument("--threads", type=positive_int, default=4)

    validation = commands.add_parser("evaluate", help="score a detector on the held-out test set")
    validation.add_argument("--weights", required=True)
    validation.add_argument("--data", required=True)
    validation.add_argument("--output", required=True)
    validation.add_argument("--batch", type=positive_int, default=8)
    validation.add_argument("--device", default="0")
    validation.add_argument("--imgsz", type=positive_int, default=640)
    validation.add_argument("--threads", type=positive_int, default=4)

    speed = commands.add_parser("benchmark", help="measure CPU and CUDA detector throughput")
    speed.add_argument("--weights", nargs="+", required=True)
    speed.add_argument("--images", type=Path, required=True)
    speed.add_argument("--devices", nargs="+", default=["cpu", "0"])
    speed.add_argument("--imgsz", type=positive_int, default=640)
    speed.add_argument("--warmup", type=positive_int, default=15)
    speed.add_argument("--frames", type=positive_int, default=80)
    speed.add_argument("--unique-images", type=positive_int, default=24)
    speed.add_argument("--threads", type=positive_int, default=4)
    speed.add_argument("--output", required=True)

    export = commands.add_parser("export", help="export a fixed-shape FP32 ONNX detector")
    export.add_argument("--weights", required=True)
    export.add_argument("--imgsz", type=positive_int, default=640)

    ort = commands.add_parser("benchmark-onnx", help="measure matching ONNX Runtime CPU and DirectML inference")
    ort.add_argument("--models", nargs="+", required=True)
    ort.add_argument("--images", type=Path, required=True)
    ort.add_argument("--dml-adapter", type=int)
    ort.add_argument("--imgsz", type=positive_int, default=640)
    ort.add_argument("--warmup", type=positive_int, default=15)
    ort.add_argument("--frames", type=positive_int, default=80)
    ort.add_argument("--unique-images", type=positive_int, default=24)
    ort.add_argument("--threads", type=positive_int, default=4)
    ort.add_argument("--output", required=True)

    inference = commands.add_parser("infer", help="annotate an image, video or webcam stream")
    inference.add_argument("--weights", required=True)
    inference.add_argument("--source", required=True)
    inference.add_argument("--output", required=True)
    inference.add_argument("--camera", default=str(Path(__file__).parent / "configs" / "camera.json"))
    inference.add_argument("--device", default="cpu")
    inference.add_argument("--imgsz", type=positive_int, default=640)
    inference.add_argument("--confidence", type=float, default=0.25)
    inference.add_argument("--max-frames", type=positive_int)
    inference.add_argument("--json")

    tracking = commands.add_parser("track", help="track objects and estimate robot-relative motion in video")
    tracking.add_argument("--weights", required=True)
    tracking.add_argument("--source", required=True, help="video file or webcam index")
    tracking.add_argument("--camera", default=str(Path(__file__).parent / "configs" / "camera.json"))
    tracking.add_argument("--robot-camera", required=True, help="camera intrinsics, mounting, and optional ground anchors")
    tracking.add_argument("--output", help="annotated MP4 file")
    tracking.add_argument("--telemetry", help="newline-delimited JSON file")
    tracking.add_argument("--summary", help="JSON run timing summary")
    tracking.add_argument("--show", action="store_true", help="show preview, press Q or Esc to stop")
    tracking.add_argument("--birdseye", action="store_true", help="append the calibrated ground-plane view")
    tracking.add_argument("--no-flow", action="store_true")
    tracking.add_argument("--device", default="cpu")
    tracking.add_argument("--dml-adapter", type=int, help="DirectML adapter index for an ONNX export")
    tracking.add_argument("--imgsz", type=positive_int, default=320)
    tracking.add_argument("--confidence", type=float, default=0.25)
    tracking.add_argument("--threads", type=positive_int, default=4)
    tracking.add_argument("--max-frames", type=positive_int)

    calibration = commands.add_parser("calibrate", help="estimate vertical focal length")
    calibration.add_argument("--object-height", type=float, required=True)
    calibration.add_argument("--distance", type=float, required=True)
    calibration.add_argument("--box-height", type=float, required=True)
    calibration.add_argument("--frame-height", type=positive_int, required=True)
    return root


def main():
    root = parser()
    args = root.parse_args()
    if args.command == "prepare":
        samples = itertools.chain.from_iterable(read_manifest(path) for path in args.manifest)
        report = build_dataset(samples, args.output, require_bdd=not args.supplement_only)
        print(json.dumps(report, indent=2))
    elif args.command == "calibrate":
        focal = focal_pixels(args.object_height, args.distance, args.box_height)
        print(json.dumps({"focal_y_px": focal, "reference_height_px": args.frame_height}, indent=2))
    elif args.command == "train":
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(args.threads)
        model = YOLO(args.model)
        model.train(
            data=str(Path(args.data).resolve()), epochs=args.epochs, imgsz=args.imgsz,
            batch=args.batch, device=args.device, workers=0, seed=args.seed,
            project=str(Path(args.project).resolve()), name=args.name, pretrained=True,
            plots=True, amp=True, deterministic=True,
        )
        print(f"Checkpoint: {model.trainer.best}")
    elif args.command == "evaluate":
        report = evaluate(args.weights, args.data, args.imgsz, args.device, args.batch,
                          Path(args.output).parent, args.threads)
        write_json(args.output, report)
    elif args.command == "export":
        from ultralytics import YOLO

        YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, batch=1, device="cpu",
                                  opset=17, dynamic=False, simplify=False, half=False, nms=False)
    elif args.command in {"benchmark", "benchmark-onnx"}:
        if not args.images.is_dir():
            root.error("benchmark requires an image directory")
        suffixes = {".jpg", ".jpeg", ".png"}
        images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in suffixes)[:args.unique_images]
        if args.command == "benchmark":
            if any(d != "cpu" and not d.isdecimal() for d in args.devices):
                root.error("use devices such as cpu or 0")
            report = benchmark(args.weights, images, args.devices, args.imgsz,
                               args.warmup, args.frames, args.threads)
        else:
            from perception.onnx_benchmark import benchmark_onnx

            if args.dml_adapter is not None and args.dml_adapter < 0:
                root.error("--dml-adapter must be zero or a positive adapter index")
            report = benchmark_onnx(args.models, images, args.dml_adapter, args.imgsz, args.warmup,
                                    args.frames, args.threads, Path(args.output).parent)
        write_json(args.output, report)
    elif args.command == "infer":
        if not 0 <= args.confidence <= 1:
            root.error("--confidence must be between 0 and 1")
        if args.source.isdecimal() and args.max_frames is None:
            root.error("webcam inference requires --max-frames")
        if args.json and Path(args.json).resolve() in {
            Path(args.output).resolve(), Path(args.source).resolve(), Path(args.weights).resolve(),
            Path(args.camera).resolve(),
        }:
            root.error("--json must be a separate output file")

        from ultralytics import YOLO
        from perception.pipeline import infer

        options = {"device": args.device, "imgsz": args.imgsz, "conf": args.confidence,
                   "rect": False, "half": False, "verbose": False}
        records = infer(YOLO(args.weights), args.source, args.output, Camera.load(args.camera),
                        options, args.max_frames)
        if args.json:
            write_json(args.json, records)
        print(f"Processed {len(records)} frame(s) to {args.output}")
    elif args.command == "track":
        if not 0 < args.confidence <= 1:
            root.error("tracking confidence must be above zero and at most one")
        if not (args.output or args.telemetry or args.show):
            root.error("track requires --output, --telemetry or --show")
        if args.source.isdecimal() and not (args.show or args.max_frames):
            root.error("headless webcam tracking requires --max-frames")
        if args.output and Path(args.output).suffix.lower() != ".mp4":
            root.error("the annotated tracking output must use the .mp4 extension")
        onnx = Path(args.weights).suffix.lower() == ".onnx"
        if args.dml_adapter is not None and (args.dml_adapter < 0 or not onnx):
            root.error("--dml-adapter requires an ONNX export and a nonnegative adapter index")
        if onnx and args.device != "cpu":
            root.error("ONNX tracking uses CPU or --dml-adapter for GPU selection")
        inputs = {Path(path).resolve() for path in (args.source, args.weights, args.camera, args.robot_camera)}
        outputs = [Path(path).resolve() for path in (args.output, args.telemetry, args.summary) if path]
        if inputs.intersection(outputs) or len(outputs) != len(set(outputs)):
            root.error("tracking output paths must be distinct and separate from the inputs")

        import cv2
        from perception.robot_geometry import RobotCamera
        from perception.tracking_detector import build_detector
        from perception.tracking_video import track_video

        if not onnx:
            import torch

            torch.set_num_threads(args.threads)
        cv2.setNumThreads(args.threads)
        camera = RobotCamera.load(args.robot_camera, Camera.load(args.camera))
        if args.birdseye and (camera.image_quad is None or not (args.output or args.show)):
            root.error("--birdseye requires ground-plane anchors and a video output or preview")
        detect = build_detector(args.weights, args.device, args.dml_adapter,
                                args.imgsz, args.threads, args.confidence)
        report = track_video(detect, args, camera)
        report["detector_backend"] = (
            f"onnx-directml:{args.dml_adapter}" if args.dml_adapter is not None
            else "onnx-cpu" if onnx else f"pytorch:{args.device}"
        )
        if args.summary:
            write_json(args.summary, report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
