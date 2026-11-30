from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .dataset import CLASSES, normalize_name


class Motion:
    """Fit a short, causal trajectory to detector-supported metric positions."""

    def __init__(self):
        self.samples = deque()
        self.method = None

    def update(self, timestamp, position, method):
        if self.method != method or (self.samples and (
            timestamp <= self.samples[-1][0] or timestamp - self.samples[-1][0] > 0.4
        )):
            self.samples.clear()
        self.method = method
        self.samples.append((timestamp, position))
        while timestamp - self.samples[0][0] > 2.0:
            self.samples.popleft()

        if len(self.samples) < 4 or timestamp - self.samples[0][0] < 0.17:
            return list(position), None, None
        times = np.array([t - timestamp for t, _ in self.samples])
        points = np.array([p for _, p in self.samples])
        acceleration = None
        if len(times) >= 12 and times[0] <= -1.2:
            design = np.column_stack((np.ones_like(times), times, 0.5 * times**2))
            acceleration = np.linalg.lstsq(design, points, rcond=None)[0][2]
        recent = times >= -0.8
        times, points = times[recent], points[recent]
        if len(times) < 4 or times[0] > -0.17:
            return list(position), None, None
        if acceleration is not None:
            points = points - 0.5 * times[:, None] ** 2 * acceleration
        design = np.column_stack((np.ones_like(times), times))
        estimated, velocity = np.linalg.lstsq(design, points, rcond=None)[0]
        return estimated.tolist(), velocity.tolist(), (acceleration.tolist() if acceleration is not None else None)


def propagate_box(previous, current, box):
    """Move a box by the median of forward/backward-consistent image features."""
    height, width = current.shape
    x1, y1, x2, y2 = np.rint(box).astype(int)
    dx, dy = (x2 - x1) // 5, (y2 - y1) // 5
    left, top = max(0, x1 + dx), max(0, y1 + dy)
    right, bottom = min(width, x2 - dx), min(height, y2 - dy)
    if right - left < 5 or bottom - top < 5:
        return None
    points = cv2.goodFeaturesToTrack(previous[top:bottom, left:right], 22, 0.01, 4)
    if points is None or len(points) < 4:
        return None
    margin = 24
    crop_left, crop_top = max(0, x1 - margin), max(0, y1 - margin)
    crop_right, crop_bottom = min(width, x2 + margin), min(height, y2 + margin)
    old_crop = previous[crop_top:crop_bottom, crop_left:crop_right]
    new_crop = current[crop_top:crop_bottom, crop_left:crop_right]
    points += np.float32([left - crop_left, top - crop_top])
    moved, status, _ = cv2.calcOpticalFlowPyrLK(old_crop, new_crop, points, None)
    if moved is None:
        return None
    tracked = status.ravel() == 1
    if tracked.sum() < 4:
        return None
    points, moved = points[tracked], moved[tracked]
    back, returned, _ = cv2.calcOpticalFlowPyrLK(new_crop, old_crop, moved, None)
    if back is None:
        return None
    valid = (returned.ravel() == 1) & (np.linalg.norm((back - points)[:, 0], axis=1) < 1.5)
    if valid.sum() < 4:
        return None
    offsets = (moved - points)[valid, 0]
    shift = np.median(offsets, axis=0)
    if np.median(np.linalg.norm(offsets - shift, axis=1)) > 3:
        return None
    propagated = np.asarray(box) + np.tile(shift, 2)
    if (not np.isfinite(propagated).all() or propagated[0] < 0 or propagated[1] < 0
            or propagated[2] >= width or propagated[3] >= height):
        return None
    return propagated.tolist()


@dataclass
class ActiveTrack:
    name: str
    measured_box: np.ndarray
    detected_at: float
    flow_box: list[float] | None
    pixel_velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    motion: Motion = field(default_factory=Motion)


def associate(tracks, boxes, names, timestamp, minimum_iou):
    if not tracks or len(boxes) == 0:
        return []
    predicted = np.array([
        state.measured_box + min(timestamp - state.detected_at, 0.2) * state.pixel_velocity
        for _, state in tracks
    ])
    left = np.maximum(predicted[:, None, :2], boxes[None, :, :2])
    right = np.minimum(predicted[:, None, 2:], boxes[None, :, 2:])
    intersect = np.maximum(0, right - left).prod(axis=2)
    area_tracks = np.maximum(0, predicted[:, 2:] - predicted[:, :2]).prod(axis=1)
    area_boxes = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    union = area_tracks[:, None] + area_boxes - intersect
    iou = np.divide(intersect, union, out=np.zeros_like(intersect), where=union > 0)
    valid = (iou >= minimum_iou) & (np.array([s.name for _, s in tracks])[:, None] == names)
    matches = []
    used_tracks, used_boxes = set(), set()
    for i, j in sorted(np.argwhere(valid), key=lambda pair: -iou[tuple(pair)]):
        if i not in used_tracks and j not in used_boxes:
            matches.append((tracks[i][0], j))
            used_tracks.add(i)
            used_boxes.add(j)
    return matches


class RoadTracker:
    def __init__(self, detect, camera, confidence, use_flow=True):
        self.detect = detect
        self.camera = camera
        self.confidence = confidence
        self.flow_seconds = 0.18 if use_flow else 0
        self.previous = None
        self.frame_size = None
        self.active = {}
        self.next_id = 1

    def step(self, frame, timestamp):
        size = frame.shape[:2]
        if self.frame_size != size:
            self.previous = None
            self.active.clear()
            self.frame_size = size
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if self.flow_seconds else None
        rows, names = self.detect(frame)
        labels = np.array([normalize_name(names[int(row[5])]) for row in rows], dtype=str)
        valid = (np.isin(labels, CLASSES) & np.isfinite(rows[:, :5]).all(axis=1)
                 & np.all(rows[:, 2:4] > rows[:, :2], axis=1))
        labels, rows = labels[valid], rows[valid]
        self.active = {i: state for i, state in self.active.items() if timestamp - state.detected_at <= 0.6}
        strong = np.flatnonzero(rows[:, 4] >= self.confidence)
        weak = np.flatnonzero(rows[:, 4] < self.confidence)

        high_matches = [(i, strong[j]) for i, j in associate(
            list(self.active.items()), rows[strong, :4], labels[strong], timestamp, 0.25
        )]
        matched_ids = {i for i, _ in high_matches}
        recent = [(i, s) for i, s in self.active.items()
                  if i not in matched_ids and timestamp - s.detected_at <= 0.2]
        low_matches = [(i, weak[j]) for i, j in associate(
            recent, rows[weak, :4], labels[weak], timestamp, 0.4
        )]
        used_strong = {j for _, j in high_matches}
        matches = high_matches + low_matches
        for j in strong:
            if j not in used_strong:
                matches.append((self.next_id, j))
                self.next_id += 1

        hits = set()
        records = []
        for track_id, j in matches:
            box, name, confidence = rows[j, :4], str(labels[j]), float(rows[j, 4])
            state = self.active.get(track_id)
            if state is None:
                state = ActiveTrack(name, box, timestamp, box.tolist())
                self.active[track_id] = state
            else:
                gap = timestamp - state.detected_at
                if gap > 0:
                    velocity = (box - state.measured_box) / gap
                    state.pixel_velocity = 0.65 * state.pixel_velocity + 0.35 * velocity
                state.measured_box, state.detected_at, state.flow_box = box, timestamp, box.tolist()
            records.append(self.record(track_id, name, box.tolist(), frame.shape, timestamp,
                                       state.motion, confidence))
            hits.add(track_id)

        for track_id in tuple(self.active.keys() - hits):
            state = self.active[track_id]
            gap = timestamp - state.detected_at
            if self.previous is not None and 0 < gap <= self.flow_seconds and state.flow_box is not None:
                state.flow_box = propagate_box(self.previous, gray, state.flow_box)
                if state.flow_box is not None:
                    cx = (state.flow_box[0] + state.flow_box[2]) / 2
                    cy = (state.flow_box[1] + state.flow_box[3]) / 2
                    if not any(x1 <= cx <= x2 and y1 <= cy <= y2
                               for x1, y1, x2, y2 in (r["xyxy"] for r in records)):
                        records.append(self.record(track_id, state.name, state.flow_box, frame.shape,
                                                   timestamp, state.motion, None))
        self.previous = gray
        return records

    def record(self, track_id, name, box, shape, timestamp, motion, confidence):
        position, method = self.camera.locate(name, box, shape)
        velocity, acceleration = None, None
        if position is not None and confidence is not None:
            position, velocity, acceleration = motion.update(timestamp, position, method)
        return {"id": track_id, "class": name, "source": "detector" if confidence is not None else "optical_flow",
                "confidence": confidence, "xyxy": box, "position_method": method, "position_m": position,
                "velocity_mps": velocity, "acceleration_mps2": acceleration}
