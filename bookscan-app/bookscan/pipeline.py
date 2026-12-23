"""Runs the stages in order. Knows the interfaces, never a specific model."""
from .imaging import crop_spine
from .interfaces import SpineDetector, SpineReader
from .models import Book, Image, Reading, ScanResult, Spine


class Pipeline:
    def __init__(
        self, detector: SpineDetector, reader: SpineReader, *, demo: bool = False
    ) -> None:
        self.detector = detector
        self.reader = reader
        self.demo = demo

    def scan(self, image: Image) -> ScanResult:
        return self.read(image, self.detect(image))

    # Detecting and reading are also separate steps, so a caller can show the
    # outlines while the slower reading is still running.

    def detect(self, image: Image) -> list[Spine]:
        spines = self.detector.detect(image)
        if len({spine.id for spine in spines}) != len(spines):
            raise ValueError("The detector returned duplicate spine ids.")
        return spines

    def read(self, image: Image, spines: list[Spine]) -> ScanResult:
        if not spines:
            return ScanResult(books=[], demo=self.demo)

        readings = self.reader.read([crop_spine(image, spine) for spine in spines])
        by_id = {reading.spine_id: reading for reading in readings}
        if len(by_id) != len(readings):
            raise ValueError("The reader returned two readings for one spine.")
        unknown = by_id.keys() - {spine.id for spine in spines}
        if unknown:
            raise ValueError(f"The reader returned unknown spine ids: {sorted(unknown)}")

        # A spine the reader skipped is kept and shown as unread.
        books = [
            Book(spine, by_id.get(spine.id, Reading(spine.id, text=None)))
            for spine in spines
        ]
        return ScanResult(books=books, demo=self.demo)
