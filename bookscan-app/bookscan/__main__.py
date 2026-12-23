"""Scan a photo from the terminal: python -m bookscan photo.jpg"""
import argparse
import json
import sys

import cv2

from .imaging import load_image
from .registry import DEFAULT_CONFIG, build_pipeline
from .rendering import draw


def main() -> None:
    parser = argparse.ArgumentParser(prog="bookscan", description="List the books in a photo.")
    parser.add_argument("photo")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--save", metavar="IMAGE", help="also save the photo with results drawn on it")
    args = parser.parse_args()
    try:
        photo = load_image(args.photo)
        result = build_pipeline(args.config).scan(photo)
        if args.save and not cv2.imwrite(args.save, draw(photo, result)):
            raise OSError(f"Could not save {args.save}")
    except (ImportError, OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")
    sys.stdout.reconfigure(encoding="utf-8")  # titles may not fit the Windows code page
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
