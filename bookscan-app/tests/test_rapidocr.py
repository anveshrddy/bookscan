import cv2
import numpy as np
import pytest

pytest.importorskip("rapidocr")
from bookscan.adapters.rapidocr import RapidOcrReader, reading_order
from bookscan.models import Crop


def box(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def test_reading_order_handles_stacked_lines():
    boxes = np.array([
        box(420, 55, 540, 80),  # A YOUNG GIRL
        box(50, 20, 400, 80),  # ANNE FRANK
        box(425, 20, 550, 45),  # THE DIARY OF
    ])
    assert reading_order(boxes) == [1, 2, 0]


def test_reads_text_and_reports_blank_as_unread():
    printed = np.full((90, 700, 3), 255, np.uint8)
    cv2.putText(printed, "THE RIGHT MIND", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
    text, blank = RapidOcrReader().read([Crop(1, printed), Crop(2, np.full_like(printed, 255))])
    assert text.text.replace(" ", "") == "THERIGHTMIND"
    assert blank.text is None
