import numpy as np
import pytest

from bookscan.models import Book, Reading, ScanResult, Spine
from bookscan.rendering import draw


@pytest.mark.parametrize("outline", [
    ((0.4, 0.1), (0.5, 0.1), (0.5, 0.9), (0.4, 0.9)),
    ((0, 0), (0.01, 0), (0.01, 1), (0, 1)),
    ((0.9, 0.97), (1, 0.97), (1, 1), (0.9, 1)),
])
def test_draw_leaves_the_photo_unchanged(outline):
    photo = np.zeros((300, 400, 3), np.uint8)
    for text in ("Une très longue étiquette " * 5, None):
        drawn = draw(photo, ScanResult([Book(Spine(1, outline), Reading(1, text))]))
        assert drawn.shape == photo.shape
        assert drawn.any() and not photo.any()
