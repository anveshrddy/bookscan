"""Data passed between pipeline stages."""
from dataclasses import dataclass
from typing import Any

import numpy as np

Image = np.ndarray  # height x width x 3, BGR, uint8
Point = tuple[float, float]  # (x, y), each scaled 0-1 across the photo


@dataclass(frozen=True)
class Spine:
    """Where one book is. Says nothing about what is written on it."""

    id: int
    # Four corners, clockwise from the spine's top-left as seen in the photo.
    outline: tuple[Point, Point, Point, Point]


@dataclass(frozen=True)
class Crop:
    """One straightened spine, cut from the full-resolution photo."""

    spine_id: int
    image: Image


@dataclass(frozen=True)
class Reading:
    spine_id: int
    text: str | None  # None means the spine could not be read
    confidence: float | None = None  # 0-1, or None if the model gives no score


@dataclass(frozen=True)
class Book:
    spine: Spine
    reading: Reading


@dataclass(frozen=True)
class ScanResult:
    books: list[Book]
    demo: bool = False  # True when any result came from a fake adapter

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form, for the web page and the command line."""
        return {
            "demo": self.demo,
            "books": [
                {
                    "id": book.spine.id,
                    "outline": [list(point) for point in book.spine.outline],
                    "text": book.reading.text,
                    "confidence": book.reading.confidence,
                }
                for book in self.books
            ],
        }
