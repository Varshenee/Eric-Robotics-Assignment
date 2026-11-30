import ast
from pathlib import Path

import numpy as np


def build_detector(weights, device, adapter, size, threads, confidence):
    threshold = min(0.1, confidence / 2)
    if Path(weights).suffix.lower() != ".onnx":
        from ultralytics import YOLO

        model = YOLO(weights)

        def detect(frame):
            prediction = model.predict(frame, device=device, imgsz=size, conf=threshold,
                                       rect=False, half=False, verbose=False)[0]
            rows = prediction.boxes.data.cpu().numpy() if prediction.boxes is not None else np.empty((0, 6))
            return rows, prediction.names

        return detect

    import onnxruntime as ort
    import cv2

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    cpu = "CPUExecutionProvider"
    dml = "DmlExecutionProvider"
    if adapter is not None and dml not in ort.get_available_providers():
        raise RuntimeError("DirectML requires the onnxruntime-directml package")
    providers = [(dml, {"device_id": adapter}), cpu] if adapter is not None else [cpu]
    session = ort.InferenceSession(str(weights), sess_options=options, providers=providers)
    if adapter is not None and dml not in session.get_providers():
        raise RuntimeError(f"DirectML failed to initialize adapter {adapter}")
    session.disable_fallback()
    model_inputs = session.get_inputs()
    if len(model_inputs) != 1 or model_inputs[0].shape != [1, 3, size, size]:
        raise ValueError("Tracking needs a fixed-shape ONNX export matching --imgsz")
    input_name = model_inputs[0].name
    names = ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])
    output_shape = session.get_outputs()[0].shape
    if len(output_shape) != 3 or output_shape[:2] != [1, 4 + len(names)]:
        raise ValueError("Tracking needs a raw YOLO detect export with NMS disabled")

    def detect(frame):
        height, width = frame.shape[:2]
        gain = min(size / width, size / height)
        new_width, new_height = round(width * gain), round(height * gain)
        left, top = (size - new_width) // 2, (size - new_height) // 2
        resized = cv2.resize(frame, (new_width, new_height))
        image = cv2.copyMakeBorder(resized, top, size - new_height - top,
                                   left, size - new_width - left, cv2.BORDER_CONSTANT,
                                   value=(114, 114, 114))
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= 255
        predictions = session.run(None, {input_name: tensor})[0][0].T
        classes = predictions[:, 4:].argmax(axis=1)
        scores = predictions[np.arange(len(classes)), 4 + classes]
        keep = scores > threshold
        xywh, scores, classes = predictions[keep, :4].copy(), scores[keep], classes[keep]
        if not len(scores):
            return np.empty((0, 6)), names
        xywh[:, :2] -= xywh[:, 2:] / 2
        indices = cv2.dnn.NMSBoxesBatched(xywh.tolist(), scores.tolist(), classes.tolist(),
                                         threshold, 0.7)
        indices = np.asarray(indices, dtype=int).ravel()[:300]
        boxes = xywh[indices]
        boxes[:, 2:] += boxes[:, :2]
        boxes = (boxes - [left, top, left, top]) / gain
        boxes = np.clip(boxes, 0, [width, height, width, height])
        return np.column_stack((boxes, scores[indices], classes[indices])), names

    return detect
