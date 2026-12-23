"""Fixed results that ignore the photo, for tests and for building the UI."""
from ..models import Crop, Image, Reading, Spine


class FakeDetector:
    def detect(self, image: Image) -> list[Spine]:
        # Five spines in a row, leaning slightly.
        return [
            Spine(
                id=i + 1,
                outline=(
                    (0.10 + i * 0.16, 0.15),
                    (0.22 + i * 0.16, 0.15),
                    (0.25 + i * 0.16, 0.85),
                    (0.13 + i * 0.16, 0.85),
                ),
            )
            for i in range(5)
        ]


class FakeReader:
    def read(self, crops: list[Crop]) -> list[Reading]:
        # Spine 3 is always unreadable, so the UI has that case to show.
        return [
            Reading(crop.spine_id, text=None)
            if crop.spine_id == 3
            else Reading(crop.spine_id, f"Demo book {crop.spine_id}", 0.9)
            for crop in crops
        ]
