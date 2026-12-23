"""StairsCutter: a small YOLO model trained on book spines.

https://huggingface.co/amih/stairscutter
"""
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from ..models import Image, Spine

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAME_SPINE = 0.35  # two boxes sharing this much of the smaller one are one book


class StairsCutterDetector:
    def __init__(
        self,
        weights: str = "models/stairscutter.pt",
        sizes: tuple[int, ...] = (640, 960, 1280),
        confidence: float = 0.25,
    ) -> None:
        path = PROJECT_ROOT / weights
        # Checked here because YOLO tries to download a file it can't find.
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing. Download stairscutter.pt from "
                "https://huggingface.co/amih/stairscutter"
            )
        self.model = YOLO(str(path))
        self.sizes = sizes
        self.confidence = confidence

    def detect(self, image: Image) -> list[Spine]:
        found = []
        for size in self.sizes:
            boxes = self.model.predict(
                image, imgsz=size, conf=self.confidence, verbose=False
            )[0].obb
            found += zip(boxes.conf.tolist(), boxes.xyxyxyxy.cpu().numpy())

        height, width = image.shape[:2]
        corners = sorted(merge(found), key=lambda box: box[:, 0].mean())
        return [
            Spine(i, tuple((float(x), float(y)) for x, y in outline))
            for i, outline in enumerate(
                (np.clip(order_corners(box) / (width, height), 0, 1) for box in corners),
                start=1,
            )
        ]


def merge(found: list[tuple[float, np.ndarray]]) -> list[np.ndarray]:
    """Keep the most confident box for each spine."""
    kept: list[np.ndarray] = []
    for _, box in sorted(found, key=lambda item: -item[0]):
        if all(overlap(box, other) < SAME_SPINE for other in kept):
            kept.append(box)
    return kept


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Shared area, as a fraction of the smaller box."""
    a, b = np.float32(order_corners(a)), np.float32(order_corners(b))
    shared, _ = cv2.intersectConvexConvex(a, b)
    return shared / max(1e-6, min(cv2.contourArea(a), cv2.contourArea(b)))


def order_corners(box: np.ndarray) -> np.ndarray:
    """Clockwise from the top-left, as Spine requires."""
    x, y = (box - box.mean(axis=0)).T
    box = box[np.argsort(np.arctan2(y, x))]  # clockwise, since y points down
    edges = np.roll(box, -1, axis=0) - box
    # Going clockwise, the top edge is the one that points right.
    top = np.argmax(edges[:, 0] / np.maximum(1e-6, np.linalg.norm(edges, axis=1)))
    return np.roll(box, -top, axis=0)
