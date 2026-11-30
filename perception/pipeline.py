from pathlib import Path

import cv2

from .dataset import CLASSES, normalize_name


COLORS = {"cone": (35, 150, 255), "barrier": (60, 220, 240), "stop sign": (65, 65, 255)}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def draw_box(frame, box, label, color, label_slots=None):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    left, top, right, bottom = (
        max(0, min(round(x1), width - 1)), max(0, min(round(y1), height - 1)),
        max(0, min(round(x2), width - 1)), max(0, min(round(y2), height - 1)),
    )
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), base = cv2.getTextSize(label, font, 0.5, 1)
    label_left = max(0, min(left, width - text_width - 8))
    text_bottom = max(text_height + 5, top - base - 4)
    if label_slots is not None:
        row_height = text_height + base + 7
        for offset in (0, -1, 1, -2, 2, -3, 3, -4, 4):
            candidate = text_bottom + offset * row_height
            bounds = (label_left, candidate - text_height - 4,
                      label_left + text_width + 8, candidate + base + 2)
            x1, y1, x2, y2 = bounds
            if y1 >= 0 and y2 < height and all(
                x2 < a or b > y2 or x1 > c or y1 > d for a, b, c, d in label_slots
            ):
                text_bottom = candidate
                label_slots.append(bounds)
                break
    cv2.rectangle(frame, (label_left, text_bottom - text_height - 4),
                  (label_left + text_width + 8, text_bottom + base + 2), color, -1)
    cv2.putText(frame, label, (label_left + 4, text_bottom), font, 0.5, (0, 0, 0), 1,
                cv2.LINE_AA)


def annotate(frame, prediction, camera):
    height = frame.shape[0]
    detections = []
    if prediction.boxes is None:
        return detections
    for x1, y1, x2, y2, confidence, class_id in prediction.boxes.data.cpu().tolist():
        name = normalize_name(prediction.names[int(class_id)])
        if name not in CLASSES:
            continue
        box = (x1, y1, x2, y2)
        depth = camera.depth_m(name, box, height)
        detections.append({"class": name, "confidence": confidence, "xyxy": box, "depth_m": depth})
        label = f"{name.title()}, ~{depth:.1f} m" if depth is not None else f"{name.title()}, N/A"
        draw_box(frame, box, label, COLORS[name])
    return detections


def infer(model, source, output, camera, options, max_frames=None):
    path = Path(source)
    output = Path(output)
    image_mode = path.suffix.lower() in IMAGE_SUFFIXES
    if path.resolve() == output.resolve():
        raise ValueError("Choose an output different from the source")
    output.parent.mkdir(parents=True, exist_ok=True)

    def process(frame):
        prediction = model.predict(frame, **options)[0]
        return annotate(frame, prediction, camera)

    if image_mode:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot decode {path}")
        records = [{"frame": 0, "detections": process(frame)}]
        if not cv2.imwrite(str(output), frame):
            raise OSError(f"Cannot write {output}")
        return records

    cap = cv2.VideoCapture(int(source) if source.isdecimal() else str(path))
    writer = None
    records = []
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open {source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not (0 < fps <= 240):
            fps = 30.0
        while max_frames is None or len(records) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (width, height))
                if not writer.isOpened():
                    raise OSError(f"Cannot create video writer for {output}")
            records.append({"frame": len(records), "detections": process(frame)})
            writer.write(frame)
        if not records:
            raise ValueError(f"No readable frames in {source}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return records
