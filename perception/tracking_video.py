import json
import math
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .pipeline import COLORS, draw_box
from .tracking import RoadTracker


def file_timestamp(position_ms, previous, fps):
    seconds = position_ms / 1000
    if math.isfinite(seconds) and seconds >= 0 and (previous is None or seconds > previous):
        return seconds, "video_timestamp"
    return (0.0 if previous is None else previous + 1 / fps), "fps_fallback"


def render(frame, tracks, camera, birdseye):
    inset = camera.birdseye(frame, tracks, size=frame.shape[0]) if birdseye else None
    label_slots = []
    for item in tracks:
        label = f"{item['class'].title()} #{item['id']}"
        if item["position_m"] is not None:
            label += f"  F {item['position_m'][1]:.1f} m"
        color = COLORS[item["class"]]
        if item["source"] == "optical_flow":
            label += "  (flow)"
            color = (175, 175, 175)
        draw_box(frame, item["xyxy"], label, color, label_slots)
    if inset is not None:
        return np.hstack((frame, inset))
    return frame


def track_video(detect, args, camera):
    live = args.source.isdecimal()
    with ExitStack() as resources:
        cap = cv2.VideoCapture(int(args.source) if live else args.source)
        resources.callback(cap.release)
        if not cap.isOpened():
            raise OSError(f"Could not open {args.source}")
        if live:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 0 < fps <= 240:
            fps = 30.0
        tracker = RoadTracker(detect, camera, args.confidence, not args.no_flow)
        telemetry = None
        if args.telemetry:
            output = Path(args.telemetry)
            output.parent.mkdir(parents=True, exist_ok=True)
            telemetry = resources.enter_context(output.open("w", encoding="utf-8"))
        window = "Robot object tracking"
        if args.show:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            resources.callback(cv2.destroyAllWindows)

        frame_index, writer = 0, None
        origin, last_timestamp = None, None
        duration = 0.0
        processing, preview_latency = deque(maxlen=10_000), deque(maxlen=10_000)
        while args.max_frames is None or frame_index < args.max_frames:
            started = perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            received = perf_counter()
            if origin is None:
                origin = received
            if live:
                timestamp, clock = received - origin, "capture_receipt"
            else:
                timestamp, clock = file_timestamp(cap.get(cv2.CAP_PROP_POS_MSEC), last_timestamp, fps)
            last_timestamp = timestamp
            camera.scale(frame.shape[1], frame.shape[0])
            tracks = tracker.step(frame, timestamp)
            if args.output or args.show:
                annotated = render(frame, tracks, camera, args.birdseye)
            if args.output and writer is None:
                output = Path(args.output)
                output.parent.mkdir(parents=True, exist_ok=True)
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (width, height))
                resources.callback(writer.release)
                if not writer.isOpened():
                    raise OSError(f"Could not write {output}")
            if writer is not None:
                writer.write(annotated)
            if telemetry is not None:
                row = {"frame": frame_index, "timestamp_s": timestamp, "timestamp_source": clock,
                       "axes": ["right", "forward"], "tracks": tracks}
                telemetry.write(json.dumps(row, allow_nan=False) + "\n")
            quit_requested = False
            if args.show:
                cv2.imshow(window, annotated)
                key = cv2.waitKey(1) & 0xFF
                quit_requested = key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
            finished = perf_counter()
            if frame_index:
                duration += finished - started
                processing.append((finished - received) * 1000)
                if args.show:
                    preview_latency.append((finished - started) * 1000)
            frame_index += 1
            if quit_requested:
                break

        if not frame_index:
            raise ValueError(f"No readable frames in {args.source}")
        return {"frames": frame_index, "nominal_source_fps": fps, "timed_frames": frame_index - 1,
                "pipeline_fps": (frame_index - 1) / duration if duration else None,
                "processing_p95_ms": float(np.percentile(processing, 95)) if processing else None,
                "read_to_preview_p95_ms": float(np.percentile(preview_latency, 95)) if preview_latency else None}
