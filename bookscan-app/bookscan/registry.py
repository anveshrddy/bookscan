"""Turns adapter names from the config into a working pipeline."""
import tomllib
from importlib import import_module
from pathlib import Path
from typing import Any

from .pipeline import Pipeline

# Name -> "module:class". Modules are imported only when selected, so a model's
# package and API key are not needed unless that model is in use.
DETECTORS = {
    "fake": "bookscan.adapters.fake:FakeDetector",
    "stairscutter": "bookscan.adapters.stairscutter:StairsCutterDetector",
}
READERS = {
    "fake": "bookscan.adapters.fake:FakeReader",
    "rapidocr": "bookscan.adapters.rapidocr:RapidOcrReader",
}

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "bookscan.toml"


def create(adapters: dict[str, str], name: str, settings: dict[str, Any] | None = None) -> Any:
    if name not in adapters:
        raise ValueError(f"Unknown adapter '{name}'. Available: {', '.join(adapters)}")
    module, class_name = adapters[name].split(":")
    return getattr(import_module(module), class_name)(**(settings or {}))


def build_pipeline(config_path: str | Path = DEFAULT_CONFIG) -> Pipeline:
    config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    missing = {"detector", "reader"} - config.keys()
    if missing:
        raise ValueError(f"{config_path} is missing: {', '.join(sorted(missing))}")
    detector, reader = config["detector"], config["reader"]
    return Pipeline(
        create(DETECTORS, detector, config.get(detector)),
        create(READERS, reader, config.get(reader)),
        demo="fake" in (detector, reader),
    )
