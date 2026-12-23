"""RapidOCR: free text recognition that runs locally.

https://github.com/RapidAI/RapidOCR
"""
import numpy as np
from rapidocr import RapidOCR

from ..models import Crop, Reading


class RapidOcrReader:
    def __init__(self, max_side: int = 960) -> None:
        # By default RapidOCR enlarges an image until its short side is 736 px.
        # That makes thin spines huge, which is about 10x slower and reads worse.
        self.engine = RapidOCR(
            params={
                "Global.log_level": "error",
                "Det.limit_type": "max",
                "Det.limit_side_len": max_side,
            }
        )

    def read(self, crops: list[Crop]) -> list[Reading]:
        return [self._read_one(crop) for crop in crops]

    def _read_one(self, crop: Crop) -> Reading:
        result = self.engine(crop.image)
        if not result.txts:
            return Reading(crop.spine_id, text=None)
        order = reading_order(np.asarray(result.boxes))
        text = " ".join(result.txts[i].strip() for i in order).strip()
        if not any(character.isalnum() for character in text):
            return Reading(crop.spine_id, text=None)
        # Longer pieces of text count for more.
        confidence = np.average(result.scores, weights=[len(t) + 1 for t in result.txts])
        return Reading(crop.spine_id, text, round(float(confidence), 3))


def reading_order(boxes: np.ndarray) -> list[int]:
    """Left to right along the spine, and top to bottom where lines are stacked."""
    left, right = boxes[:, :, 0].min(axis=1), boxes[:, :, 0].max(axis=1)
    middle = boxes[:, :, 1].mean(axis=1)
    columns: list[list[int]] = []
    column_right = 0.0
    for i in np.argsort(left).tolist():
        # A line belongs to the column if at least half of it sits within it.
        if columns and (left[i] + right[i]) / 2 < column_right:
            columns[-1].append(i)
            column_right = max(column_right, right[i])
        else:
            columns.append([i])
            column_right = right[i]
    return [i for column in columns for i in sorted(column, key=lambda i: middle[i])]
