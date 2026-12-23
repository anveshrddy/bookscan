"""Draws a scan onto its photo."""
import cv2
import numpy as np

from .models import Image, ScanResult

READ, UNREAD = (80, 200, 0), (0, 140, 255)  # BGR green and orange


def draw(image: Image, result: ScanResult) -> Image:
    """Return a copy of the photo with each spine outlined, numbered and labelled."""
    canvas = image.copy()
    height, width = image.shape[:2]
    scale = max(height, width) / 1200
    line = max(1, round(3 * scale))

    for book in result.books:
        corners = (np.array(book.spine.outline) * (width, height)).astype(np.int32)
        color = READ if book.reading.text else UNREAD
        cv2.polylines(canvas, [corners], True, color, line, cv2.LINE_AA)

        # OpenCV's built-in font only covers ASCII.
        label = f"{book.spine.id} {book.reading.text or 'unread'}"
        label = label.encode("ascii", "replace").decode()
        size, thickness = 0.5 * scale, max(1, round(scale))
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, size, thickness
        )
        pad = max(2, round(5 * scale))
        tag = np.full((text_height + 3 * pad, text_width + 2 * pad, 3), color, np.uint8)
        cv2.putText(tag, label, (pad, text_height + pad), cv2.FONT_HERSHEY_SIMPLEX,
                    size, (0, 0, 0), thickness, cv2.LINE_AA)

        # Lay the label along the middle of the spine, starting at its top (or its
        # left end, for a book lying flat).
        top_left, top_right, bottom_right, bottom_left = corners.astype(float)
        start, end = (top_left + top_right) / 2, (bottom_left + bottom_right) / 2
        if np.linalg.norm(end - start) < np.linalg.norm(top_right - top_left):
            start, end = (top_left + bottom_left) / 2, (top_right + bottom_right) / 2
        along = (end - start) / max(1e-6, np.linalg.norm(end - start))
        down = np.array([-along[1], along[0]])  # from the label's top to its bottom
        origin = start + along * 2 * pad - down * tag.shape[0] / 2
        placement = np.column_stack([along, down, origin])
        mask = np.full(tag.shape[:2], 255, np.uint8)
        placed = cv2.warpAffine(tag, placement, (width, height), borderMode=cv2.BORDER_REPLICATE)
        covered = cv2.warpAffine(mask, placement, (width, height)) > 127
        canvas[covered] = placed[covered]
    return canvas
