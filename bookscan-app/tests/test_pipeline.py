import json

import numpy as np
import pytest

from bookscan.models import Reading, Spine
from bookscan.pipeline import Pipeline
from bookscan.registry import build_pipeline

PHOTO = np.zeros((300, 400, 3), np.uint8)
BOX = ((0.1, 0.1), (0.2, 0.1), (0.2, 0.9), (0.1, 0.9))


class StubDetector:
    def __init__(self, *ids):
        self.ids = ids

    def detect(self, image):
        return [Spine(i, BOX) for i in self.ids]


class StubReader:
    def __init__(self, *readings):
        self.readings = readings
        self.crops = None

    def read(self, crops):
        self.crops = crops
        return list(self.readings)


def test_fake_config_scans_end_to_end(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('detector = "fake"\nreader = "fake"')
    result = build_pipeline(config).scan(PHOTO)
    texts = [book.reading.text for book in result.books]
    assert texts == ["Demo book 1", "Demo book 2", None, "Demo book 4", "Demo book 5"]
    assert result.demo
    json.dumps(result.to_dict())


def test_reader_gets_crops_and_results_match_by_id():
    reader = StubReader(Reading(2, "second"), Reading(1, "first"))
    result = Pipeline(StubDetector(1, 2), reader).scan(PHOTO)
    assert [c.spine_id for c in reader.crops] == [1, 2]
    assert all(c.image.size < PHOTO.size for c in reader.crops)
    assert [(b.spine.id, b.reading.text) for b in result.books] == [(1, "first"), (2, "second")]
    assert not result.demo


def test_skipped_spine_is_kept_as_unread():
    result = Pipeline(StubDetector(1, 2), StubReader(Reading(1, "first"))).scan(PHOTO)
    assert [b.reading.text for b in result.books] == ["first", None]


def test_reader_is_not_called_without_spines():
    reader = StubReader()
    assert Pipeline(StubDetector(), reader).scan(PHOTO).books == []
    assert reader.crops is None


@pytest.mark.parametrize(
    "detector, reader",
    [
        (StubDetector(1, 1), StubReader()),
        (StubDetector(1), StubReader(Reading(9, "x"))),
        (StubDetector(1), StubReader(Reading(1, "x"), Reading(1, "y"))),
    ],
    ids=["duplicate spine", "unknown reading", "duplicate reading"],
)
def test_bad_adapter_output_is_rejected(detector, reader):
    with pytest.raises(ValueError):
        Pipeline(detector, reader).scan(PHOTO)


@pytest.mark.parametrize("config", ['detector = "nope"\nreader = "fake"', 'detector = "fake"'])
def test_bad_config_is_rejected(tmp_path, config):
    path = tmp_path / "config.toml"
    path.write_text(config)
    with pytest.raises(ValueError):
        build_pipeline(path)
