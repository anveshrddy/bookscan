import cv2
import numpy as np
import pytest

pytest.importorskip("ultralytics")
from bookscan.adapters.stairscutter import merge, order_corners


@pytest.mark.parametrize("size, angle", [((40, 300), 0), ((40, 300), 20), ((40, 300), -20), ((300, 40), 0), ((300, 40), 10)])
@pytest.mark.parametrize("shuffle", [[0, 1, 2, 3], [2, 3, 0, 1], [3, 2, 1, 0]])
def test_corners_start_top_left_and_go_clockwise(size, angle, shuffle):
    box = cv2.boxPoints(((500, 500), size, angle))[shuffle]
    top_left, top_right, bottom_right, bottom_left = order_corners(box)
    assert top_left[0] < top_right[0] and bottom_left[0] < bottom_right[0]
    assert top_left[1] < bottom_left[1] and top_right[1] < bottom_right[1]


def test_merge_keeps_best_box_per_spine():
    def box(x):
        return cv2.boxPoints(((x, 200), (40, 300), 0))

    kept = merge([(0.5, box(102)), (0.9, box(100)), (0.4, box(145))])
    assert [round(float(b[:, 0].mean())) for b in kept] == [100, 145]
