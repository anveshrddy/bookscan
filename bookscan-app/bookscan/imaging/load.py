from pathlib import Path

import cv2
import numpy as np

from ..models import Image


def load_image(source: str | Path | bytes) -> Image:
    """Load a photo from a path or uploaded bytes, applying its EXIF rotation."""
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    # imdecode rather than imread: it takes uploads directly, and imread fails on
    # non-English Windows paths. It raises on empty input, hence the check.
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ValueError("That file is not an image that can be read.")
    return image
