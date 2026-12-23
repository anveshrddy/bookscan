# BookScan

A web app for library visitors. Enter the book you want, photograph a shelf, and
BookScan highlights where the book is.

It runs on your own computer: no API key, and photos are kept in memory only.

## Set up

Needs Python 3.11 or newer. On Windows:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-local.txt
```

Then download `stairscutter.pt` from https://huggingface.co/amih/stairscutter into
a `models` folder here.

## Run

```
.venv\Scripts\python -m web
```

Open http://localhost:5000. To use a phone on the same Wi-Fi, add `--host 0.0.0.0`
and open `http://<this computer's IP address>:5000` on it. Anyone on that network
can then open the app too.

To list every book in a photo from the terminal:

```
.venv\Scripts\python -m bookscan photo.jpg --save result.jpg
```

## How it works

```
photo -> find spines -> crop and straighten -> read text -> match the wanted book
```

| Path | Job |
|---|---|
| `bookscan/pipeline.py` | Runs the stages in order |
| `bookscan/adapters/` | One file per model, chosen in `bookscan.toml` |
| `bookscan/imaging/` | Loads photos and crops spines |
| `bookscan/matching.py` | Finds the wanted book, allowing for misread text |
| `bookscan/rendering.py` | Draws results on a photo, for the terminal |
| `web/` | The web app |

`app.py`, `src/`, `templates/` and `requirements.txt` belong to the earlier version.

## Test

```
.venv\Scripts\python -m pytest --ignore=tests/test_book_detector.py
```

The ignored file tests the earlier version.

## Licences

StairsCutter and Ultralytics YOLO are AGPL-3.0, which has conditions for sharing or
hosting this app. RapidOCR is Apache-2.0. The Atkinson Hyperlegible Next font is
under the SIL Open Font License.
