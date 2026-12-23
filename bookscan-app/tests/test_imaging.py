import cv2
import numpy as np
import pytest

from bookscan.imaging import crop_spine, load_image
from bookscan.models import Spine

RED, GREEN, BLUE = (0, 0, 255), (0, 255, 0), (255, 0, 0)


def test_load_from_path_and_bytes(tmp_path):
    photo = tmp_path / "étagère.png"
    photo.write_bytes(cv2.imencode(".png", np.full((20, 30, 3), 128, np.uint8))[1])
    assert load_image(photo).shape == (20, 30, 3)
    assert load_image(photo.read_bytes()).shape == (20, 30, 3)


def test_load_applies_exif_rotation():
    jpeg = cv2.imencode(".jpg", np.zeros((20, 30, 3), np.uint8))[1].tobytes()
    # Minimal EXIF block with orientation 6 (rotate 90 degrees clockwise).
    tiff = b"MM\x00*\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06\x00\x00\x00\x00\x00\x00"
    body = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + (len(body) + 2).to_bytes(2, "big") + body
    assert load_image(jpeg[:2] + app1 + jpeg[2:]).shape == (30, 20, 3)


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_load_rejects_non_images(data):
    with pytest.raises(ValueError):
        load_image(data)


def test_crop_straightens_leaning_spine():
    # A leaning spine: red top half, blue bottom half, on green.
    image = np.full((1000, 500, 3), GREEN, np.uint8)
    cv2.fillPoly(image, [np.array([[100, 100], [200, 100], [250, 500], [150, 500]])], RED)
    cv2.fillPoly(image, [np.array([[150, 500], [250, 500], [300, 900], [200, 900]])], BLUE)
    outline = ((0.2, 0.1), (0.4, 0.1), (0.6, 0.9), (0.4, 0.9))

    crop = crop_spine(image, Spine(4, outline))

    assert crop.spine_id == 4
    height, width = crop.image.shape[:2]
    assert (height, width) == pytest.approx((116, 822), abs=2)
    # The top of the book ends up on the left, with no background inside.
    inside = crop.image[15:-15]
    assert (inside[:, 20:400] == RED).all()
    assert (inside[:, 425:-20] == BLUE).all()


def test_crop_at_photo_edge():
    image = np.zeros((100, 100, 3), np.uint8)
    crop = crop_spine(image, Spine(1, ((0, 0), (0.2, 0), (0.2, 1), (0, 1))))
    assert crop.image.shape[1] > crop.image.shape[0]


def test_crop_rejects_empty_outline():
    with pytest.raises(ValueError, match="no area"):
        crop_spine(np.zeros((10, 10, 3), np.uint8), Spine(1, ((0.5, 0.5),) * 4))
