import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Camera:
    focal_y_px: float
    reference_height_px: int
    minimum_box_height_px: float
    object_heights_m: dict[str, float]

    def __post_init__(self):
        values = (self.focal_y_px, self.reference_height_px,
                  self.minimum_box_height_px, *self.object_heights_m.values())
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("Camera dimensions and focal length must be finite and positive")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as file:
            return cls(**json.load(file))

    def depth_m(self, name, box, frame_height):
        _, top, _, bottom = box
        pixels = bottom - top
        height_m = self.object_heights_m.get(name)
        if (
            height_m is None or not math.isfinite(pixels) or frame_height <= 0
            or pixels < self.minimum_box_height_px or top <= 1 or bottom >= frame_height - 1
        ):
            return None
        focal_y = self.focal_y_px * frame_height / self.reference_height_px
        return focal_y * height_m / pixels


def focal_pixels(object_height_m, distance_m, box_height_px):
    values = (object_height_m, distance_m, box_height_px)
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("Calibration measurements must be finite and positive")
    return distance_m * box_height_px / object_height_m
