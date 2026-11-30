import json
import math

import cv2
import numpy as np


class RobotCamera:
    """Project detections into the robot's right/forward coordinate frame."""

    def __init__(self, profile, camera):
        self.camera = camera
        self.width, self.height = profile["image_size_px"]
        self.fx = float(profile["focal_x_px"])
        self.cx, self.cy = profile["principal_point_px"]
        self.offset = np.asarray(profile["camera_origin_robot_m"], dtype=float)
        self.rotation = np.asarray(profile["camera_to_robot_rotation"], dtype=float)
        if (self.width <= 0 or self.height != camera.reference_height_px
                or not all(math.isfinite(v) for v in (self.fx, self.cx, self.cy))
                or self.fx <= 0 or not (0 <= self.cx < self.width and 0 <= self.cy < self.height)):
            raise ValueError("Invalid intrinsics or mismatched camera reference heights")
        if (self.offset.shape != (3,) or not np.isfinite(self.offset).all()
                or self.rotation.shape != (3, 3)
                or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(self.rotation), 1, atol=1e-4)):
            raise ValueError("Camera mounting requires a finite origin and a proper 3x3 rotation")

        self.image_quad = None
        if "ground_plane" in profile:
            plane = profile["ground_plane"]
            self.image_quad = self._quad(plane["image_points_px"])
            self.ground_quad = self._quad(plane["robot_points_m"])
            if (np.any(self.image_quad < 0)
                    or np.any(self.image_quad >= [self.width, self.height])
                    or np.any(self.ground_quad[:, 1] <= 0)):
                raise ValueError("Ground calibration points must be inside the image and ahead of the robot")
            self.image_to_ground = cv2.getPerspectiveTransform(self.image_quad, self.ground_quad)

    @staticmethod
    def _quad(points):
        quad = np.asarray(points, dtype=np.float32)
        if (quad.shape != (4, 2) or not np.isfinite(quad).all()
                or not cv2.isContourConvex(quad) or abs(cv2.contourArea(quad)) < 1e-5):
            raise ValueError("Ground calibration requires four ordered points forming a convex quadrilateral")
        return quad

    @classmethod
    def load(cls, path, camera):
        with open(path, encoding="utf-8-sig") as source:
            return cls(json.load(source), camera)

    def scale(self, width, height):
        if abs(width - height * self.width / self.height) > 1:
            raise ValueError("Video aspect ratio differs from calibration. Use an uncropped view with matching aspect ratio.")
        return height / self.height

    def locate(self, name, box, frame_shape):
        height, width = frame_shape[:2]
        scale = self.scale(width, height)
        x1, y1, x2, y2 = box
        if x1 <= 1 or x2 >= width - 1 or y2 >= height - 1:
            return None, None
        center_x = (x1 + x2) / (2 * scale)
        contact = (center_x, y2 / scale)
        if (name in {"cone", "barrier"} and self.image_quad is not None
                and cv2.pointPolygonTest(self.image_quad, contact, False) >= 0):
            point = cv2.perspectiveTransform(np.float64([[contact]]), self.image_to_ground)[0, 0]
            if np.isfinite(point).all() and point[1] > 0:
                return point.tolist(), "ground_plane"
        depth = self.camera.depth_m(name, box, height)
        if depth is None:
            return None, None
        center_y = (y1 + y2) / (2 * scale)
        ray = np.array([(center_x - self.cx) / self.fx,
                        (center_y - self.cy) / self.camera.focal_y_px, 1])
        right, _, forward = self.rotation @ (ray * depth) + self.offset
        return ([float(right), float(forward)], "box_height") if forward > 0 else (None, None)

    def birdseye(self, frame, detections, size=360):
        scale = self.scale(frame.shape[1], frame.shape[0])
        origin = np.array([0.0, 0.0])
        lower = np.minimum(self.ground_quad.min(axis=0), origin)
        upper = np.maximum(self.ground_quad.max(axis=0), origin)
        pixels_per_m = (size - 32) / max(upper - lower)

        def canvas(points):
            points = (np.asarray(points) - lower) * pixels_per_m
            return np.stack((16 + points[..., 0], size - 16 - points[..., 1]), axis=-1)

        target = canvas(self.ground_quad).astype(np.float32)
        transform = cv2.getPerspectiveTransform(self.image_quad * scale, target)
        view = cv2.warpPerspective(frame, transform, (size, size))
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillConvexPoly(mask, target.astype(int), 255)
        view[mask == 0] = (28, 28, 28)
        cv2.polylines(view, [target.astype(np.int32)], True, (220, 220, 220), 1)
        cv2.putText(view, "Ground plane", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.circle(view, tuple(canvas(origin).astype(int)), 5, (255, 255, 255), -1)
        for item in detections:
            if item["position_method"] != "ground_plane":
                continue
            point = tuple(canvas(item["position_m"]).astype(int))
            color = (35, 190, 255) if item["source"] == "detector" else (150, 150, 150)
            cv2.circle(view, point, 5, color, -1)
            cv2.putText(view, str(item["id"]), (point[0] + 5, point[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        return view
