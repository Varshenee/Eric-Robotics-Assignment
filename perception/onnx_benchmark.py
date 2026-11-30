import json
import platform
import tempfile
from collections import Counter
from pathlib import Path

from .experiments import decode_images, time_predictions


CPU = "CPUExecutionProvider"
DML = "DmlExecutionProvider"


def benchmark_onnx(models, images, adapter, imgsz, warmup, frames, threads, scratch):
    import cv2
    import numpy as np
    import onnxruntime as ort
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.nms import non_max_suppression

    if adapter is not None and DML not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime has no DirectML execution provider")
    cv2.setNumThreads(threads)
    torch.set_num_threads(threads)
    decoded = decode_images(images)
    letterbox = LetterBox((imgsz, imgsz), auto=False)
    scratch = Path(scratch).resolve()
    scratch.mkdir(parents=True, exist_ok=True)

    def create_session(model, provider, profile=None):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if profile:
            options.enable_profiling = True
            options.profile_file_prefix = str(profile)
        providers = [(DML, {"device_id": adapter}), CPU] if provider == DML else [CPU]
        session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
        if provider not in session.get_providers():
            raise RuntimeError(f"ONNX Runtime could not initialize {provider}")
        session.disable_fallback()
        return session

    def predict(session, index):
        frame = decoded[index % len(decoded)]
        image = letterbox(image=frame)
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= 255
        outputs = session.run(None, {session.get_inputs()[0].name: tensor})
        boxes = non_max_suppression(torch.from_numpy(outputs[0]), conf_thres=0.25,
                                    iou_thres=0.7, max_det=300)
        return boxes

    measurements = []
    providers = (CPU,) if adapter is None else (CPU, DML)
    for model in models:
        model = Path(model)
        for provider in providers:
            with tempfile.TemporaryDirectory(dir=scratch) as directory:
                diagnostic = create_session(model, provider, Path(directory) / "profile")
                predict(diagnostic, 0)
                profile = Path(diagnostic.end_profiling())
                events = json.loads(profile.read_text(encoding="utf-8"))
                execution = Counter(event["args"]["provider"] for event in events
                                    if event.get("cat") == "Node" and "provider" in event.get("args", {}))
                del diagnostic
            if not execution[provider]:
                raise RuntimeError(f"Profiling found no model operators executed on {provider}")
            session = create_session(model, provider)
            timings = time_predictions(lambda index: predict(session, index), warmup, frames)
            measurements.append({
                "model": str(model), "size_mib": model.stat().st_size / 1024**2, "provider": provider,
                "dml_adapter": adapter if provider == DML else None,
                "profiled_node_events": dict(execution),
                **timings,
            })
            del session
    return {
        "imgsz": imgsz, "warmup": warmup, "frames": frames, "batch": 1, "precision": "FP32",
        "cpu_threads": threads, "platform": platform.platform(), "onnxruntime": ort.__version__,
        "images": [str(image) for image in images], "measurements": measurements,
    }
