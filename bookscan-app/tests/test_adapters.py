"""Contract checks, run against every registered adapter."""
import numpy as np
import pytest

from bookscan.models import Crop
from bookscan.registry import DETECTORS, READERS, create


def create_or_skip(adapters, name):
    try:
        return create(adapters, name)
    except (ImportError, FileNotFoundError) as error:
        pytest.skip(f"{name} is not installed: {error}")


@pytest.mark.parametrize("name", DETECTORS)
def test_detector_contract(name):
    spines = create_or_skip(DETECTORS, name).detect(np.zeros((300, 400, 3), np.uint8))

    assert len({s.id for s in spines}) == len(spines)
    for spine in spines:
        assert len(spine.outline) == 4
        assert all(0 <= value <= 1 for point in spine.outline for value in point)
        # Positive shoelace area means clockwise, since y points down.
        pairs = zip(spine.outline, spine.outline[1:] + spine.outline[:1])
        assert sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in pairs) > 0


@pytest.mark.parametrize("name", READERS)
def test_reader_contract(name):
    crops = [Crop(i, np.zeros((40, 300, 3), np.uint8)) for i in (7, 3)]
    readings = create_or_skip(READERS, name).read(crops)

    ids = [r.spine_id for r in readings]
    assert len(set(ids)) == len(ids)
    assert set(ids) <= {7, 3}
    for reading in readings:
        assert reading.text is None or reading.text.strip()
        assert reading.confidence is None or 0 <= reading.confidence <= 1
