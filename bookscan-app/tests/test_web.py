import io

import cv2
import numpy as np
import pytest

pytest.importorskip("flask")
from bookscan.adapters.fake import FakeDetector, FakeReader
from bookscan.pipeline import Pipeline
from web import MAX_SCANS, create_app


class CountingReader(FakeReader):
    calls = 0

    def read(self, crops):
        self.calls += 1
        return super().read(crops)


@pytest.fixture
def reader():
    return CountingReader()


@pytest.fixture
def client(reader):
    return create_app(Pipeline(FakeDetector(), reader, demo=True)).test_client()


def upload(client, data=None):
    if data is None:
        data = cv2.imencode(".jpg", np.zeros((300, 400, 3), np.uint8))[1].tobytes()
    return client.post("/api/scans", data={"photo": (io.BytesIO(data), "shelf.jpg")})


def test_page_loads(client):
    page = client.get("/")
    assert page.status_code == 200 and b"Which book" in page.data


def test_scan_then_search(client, reader):
    scan = upload(client).json
    assert len(scan["spines"]) == 5

    url = f"/api/scans/{scan['id']}"
    result = client.post(f"{url}/search", json={"wanted": ["Demo book 4", "Moby-Dick"]}).json
    assert len(result["books"]) == 5
    assert result["matches"][0]["spine_ids"][0] == 4
    assert result["matches"][1]["status"] == "not_seen"

    client.post(f"{url}/search", json={"wanted": ["Demo"]})
    assert reader.calls == 1  # a second search reuses the text already read

    crop = client.get(f"{url}/spines/1.jpg")
    assert crop.mimetype == "image/jpeg" and crop.data
    assert client.get(f"{url}/spines/99.jpg").status_code == 404


@pytest.mark.parametrize("data", [b"", b"not a photo"])
def test_bad_photo_is_explained(client, data):
    response = upload(client, data)
    assert response.status_code == 400 and "photo" in response.json["error"]


@pytest.mark.parametrize(
    "body",
    [None, [], {}, {"wanted": []}, {"wanted": "x"}, {"wanted": [" "]}, {"wanted": [1]}],
)
def test_bad_search_is_rejected(client, body):
    scan = upload(client).json
    assert client.post(f"/api/scans/{scan['id']}/search", json=body).status_code == 400


def test_old_scans_expire(client):
    first = upload(client).json["id"]
    for _ in range(MAX_SCANS):
        upload(client)
    response = client.post(f"/api/scans/{first}/search", json={"wanted": ["x"]})
    assert response.status_code == 404 and "expired" in response.json["error"]
