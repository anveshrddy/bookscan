import cv2
import numpy as np

from ..models import Crop, Image, Spine

PADDING = 0.08  # margin on every side, as a fraction of the spine's thickness


def crop_spine(image: Image, spine: Spine) -> Crop:
    """Cut out one spine and straighten it so its long side is horizontal."""
    height, width = image.shape[:2]
    corners = np.array(spine.outline, dtype=np.float32) * (width, height)
    top_left, top_right, bottom_right, bottom_left = corners

    across = (top_right - top_left + bottom_right - bottom_left) / 2
    down = (bottom_left - top_left + bottom_right - top_right) / 2
    crop_width, crop_height = np.linalg.norm(across), np.linalg.norm(down)
    if min(crop_width, crop_height) < 1:
        raise ValueError(f"Spine {spine.id} has an outline with no area.")

    # Widen the outline so a slightly tight one doesn't cut off letters.
    padding = PADDING * min(crop_width, crop_height)
    x = across / crop_width * padding
    y = down / crop_height * padding
    corners = corners + np.array([-x - y, x - y, x + y, -x + y])

    out_width = max(1, round(float(crop_width + 2 * padding)))
    out_height = max(1, round(float(crop_height + 2 * padding)))
    target = np.array(
        [[0, 0], [out_width, 0], [out_width, out_height], [0, out_height]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    straight = cv2.warpPerspective(
        image, transform, (out_width, out_height), borderMode=cv2.BORDER_REPLICATE
    )

    # Most English spines read top to bottom, which this turn makes upright.
    if out_height > out_width:
        straight = cv2.rotate(straight, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return Crop(spine.id, straight)
