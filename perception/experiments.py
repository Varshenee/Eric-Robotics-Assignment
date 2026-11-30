import json
import platform
import statistics
import time
from pathlib import Path

from .dataset import CLASSES


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def time_predictions(predict, warmup, frames):
    for index in range(warmup):
        predict(index)
    durations = []
    for index in range(frames):
        started = time.perf_counter()
        predict(index)
        durations.append(time.perf_counter() - started)
    p95_index = (95 * frames + 99) // 100 - 1
    return {"fps": frames / sum(durations), "median_ms": statistics.median(durations) * 1000,
            "p95_ms": sorted(durations)[p95_index] * 1000}


def decode_images(images):
    import cv2

    if not images:
        raise ValueError("No benchmark images found")
    frames = [cv2.imread(str(image)) for image in images]
    if any(frame is None for frame in frames):
        raise ValueError("One or more benchmark images could not be decoded")
    return frames


def benchmark(weights, images, devices, imgsz, warmup, frames, cpu_threads):
    import cv2
    import torch
    import ultralytics

    decoded = decode_images(images)
    torch.set_num_threads(cpu_threads)
    cv2.setNumThreads(cpu_threads)
    measurements = []
    for weight in weights:
        if not Path(weight).is_file():
            raise FileNotFoundError(weight)
        for device in devices:
            model = ultralytics.YOLO(weight)
            if device != "cpu" and not torch.cuda.is_available():
                raise RuntimeError(f"Requested CUDA device {device}, but CUDA is unavailable")

            def predict(index):
                result = model.predict(
                    decoded[index % len(decoded)], device=device, imgsz=imgsz, verbose=False,
                    rect=False, half=False, conf=0.25, iou=0.7, max_det=300,
                )[0]
                if result.boxes is not None:
                    result.boxes.data.cpu()
                if device != "cpu":
                    torch.cuda.synchronize(int(device))

            measurements.append({
                "weights": str(weight),
                "size_mib": Path(weight).stat().st_size / 1024**2,
                "device": device,
                "hardware": torch.cuda.get_device_name(int(device)) if device != "cpu"
                else platform.processor(),
                **time_predictions(predict, warmup, frames),
            })
    return {
        "imgsz": imgsz, "warmup": warmup, "frames": frames, "batch": 1,
        "precision": "FP32", "cpu_threads": cpu_threads,
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "platform": platform.platform(), "images": [str(image) for image in images],
        "measurements": measurements,
    }


def evaluate(weights, data, imgsz, device, batch, project, threads):
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(threads)
    model = YOLO(weights)
    if tuple(model.names.values()) != CLASSES:
        raise ValueError("Evaluation requires a checkpoint with the three project classes")
    metrics = model.val(
        data=data, split="test", imgsz=imgsz, batch=batch, device=device, workers=0,
        plots=True, project=str(Path(project).resolve()), name="plots",
    )
    per_class = {
        CLASSES[int(class_id)]: {"ap50": float(ap50), "map50_95": float(mean_ap)}
        for class_id, ap50, mean_ap in zip(
            metrics.box.ap_class_index, metrics.box.ap50, metrics.box.ap, strict=True,
        )
    }
    return {
        "weights": weights, "split": "test", "imgsz": imgsz, "device": device,
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
        "per_class": per_class, "plots": str(metrics.save_dir),
    }
