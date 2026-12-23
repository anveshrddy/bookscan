"""The two roles a model can fill. Adapters implement these."""
from typing import Protocol

from .models import Crop, Image, Reading, Spine


class SpineDetector(Protocol):
    def detect(self, image: Image) -> list[Spine]:
        """Return every spine found, each with a unique id."""
        ...


class SpineReader(Protocol):
    def read(self, crops: list[Crop]) -> list[Reading]:
        """Read each crop, matching results to crops by spine_id.

        Crops are horizontal, but their text may be upside down. Return text=None
        for a crop that can't be read. Raise if the model itself fails, such as
        for a bad API key.
        """
        ...
