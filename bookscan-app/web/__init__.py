"""The visitor-facing web app: search for a book, photograph a shelf, see where it is.

Scans are kept in memory only, for the few most recent photos, and never saved.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import Lock
from uuid import uuid4

import cv2
from flask import Flask, Response, abort, jsonify, render_template, request

from bookscan.imaging import crop_spine, load_image
from bookscan.matching import find
from bookscan.models import Image, ScanResult, Spine
from bookscan.pipeline import Pipeline
from bookscan.registry import build_pipeline

MAX_UPLOAD_MB = 25
MAX_SCANS = 20
MAX_WANTED = 20
MAX_WANTED_LENGTH = 200


@dataclass
class Scan:
    photo: Image
    spines: list[Spine]
    result: ScanResult | None = None
    lock: Lock = field(default_factory=Lock)


def create_app(pipeline: Pipeline | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    pipeline = pipeline or build_pipeline()
    model_lock = Lock()  # the models are not safe to use from two requests at once
    scans: OrderedDict[str, Scan] = OrderedDict()
    scans_lock = Lock()

    def get_scan(scan_id: str) -> Scan:
        with scans_lock:
            scan = scans.get(scan_id)
        if scan is None:
            abort(404, "That scan has expired. Please take the photo again.")
        return scan

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.post("/api/scans")
    def start_scan() -> Response:
        """Find the spines. Reading them is a separate, slower request."""
        upload = request.files.get("photo")
        if upload is None:
            abort(400, "No photo was sent.")
        try:
            photo = load_image(upload.read())
        except (ValueError, cv2.error):
            abort(400, "That file isn't a photo we can open. Try a JPEG or PNG.")
        with model_lock:
            spines = pipeline.detect(photo)

        scan_id = uuid4().hex
        with scans_lock:
            scans[scan_id] = Scan(photo, spines)
            while len(scans) > MAX_SCANS:
                scans.popitem(last=False)
        return jsonify(
            id=scan_id, spines=[{"id": s.id, "outline": s.outline} for s in spines]
        )

    @app.post("/api/scans/<scan_id>/search")
    def search(scan_id: str) -> Response:
        """Read the spines, once per scan, and look for each wanted book."""
        wanted = parse_wanted(request.get_json(silent=True))
        if wanted is None:
            abort(400, "Enter the title or author you are looking for.")
        scan = get_scan(scan_id)
        with scan.lock:
            if scan.result is None:
                with model_lock:
                    scan.result = pipeline.read(scan.photo, scan.spines)
        return jsonify(scan.result.to_dict() | {"matches": find(wanted, scan.result.books)})

    @app.get("/api/scans/<scan_id>/spines/<int:spine_id>.jpg")
    def spine_image(scan_id: str, spine_id: int) -> Response:
        scan = get_scan(scan_id)
        spine = next((s for s in scan.spines if s.id == spine_id), None)
        if spine is None:
            abort(404, "No such spine.")
        _, data = cv2.imencode(".jpg", crop_spine(scan.photo, spine).image)
        return Response(
            data.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "private, no-store"}
        )

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(413)
    @app.errorhandler(500)
    def show_error(error) -> tuple[Response, int]:
        message = {
            413: f"That photo is over {MAX_UPLOAD_MB} MB. Try a smaller one.",
            500: "Something went wrong while scanning.",
        }.get(error.code, error.description)
        return jsonify(error=message), error.code

    return app


def parse_wanted(body: object) -> list[str] | None:
    """The books to look for, or None if the request isn't valid."""
    wanted = body.get("wanted") if isinstance(body, dict) else None
    if not isinstance(wanted, list) or not 1 <= len(wanted) <= MAX_WANTED:
        return None
    for item in wanted:
        if not isinstance(item, str) or not 0 < len(item.strip()) <= MAX_WANTED_LENGTH:
            return None
    return wanted
