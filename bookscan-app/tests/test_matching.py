import pytest

from bookscan.matching import find, find_one
from bookscan.models import Book, Reading, Spine

# What the pipeline really read from a test photo, mistakes included.
SHELF = [
    "AlgorithmsIN C++ THRDEDUION SEDGEWICK",
    "RAIFEATHE A RT &SCIENCE OF NEGOTIATION BELKNAPHRNURD",
    "PLATO'SREPUBLIC M.A. GRUDE",
    "OOO HOURS FIND A FULFILLING CAREER THAT DOES GOOD",
    "ANNEFRANK THEDIARY OF A YOENG GIBL",
    "BEYUND GOOD AND EVIL",
    None,
]
BOOKS = [
    Book(Spine(i, ((0, 0),) * 4), Reading(i, text)) for i, text in enumerate(SHELF, start=1)
]


@pytest.mark.parametrize(
    "wanted, spine_id",
    [
        ("Algorithms in C++", 1),
        ("sedgewick algorithms", 1),
        ("The Art and Science of Negotiation", 2),
        ("Plato’s Republic", 3),
        ("80,000 Hours", 4),
        ("Anne Frank", 5),
        ("The Diary of a Young Girl", 5),
        ("Beyond Good and Evil", 6),
    ],
)
def test_finds_misread_books(wanted, spine_id):
    match = find_one(wanted, BOOKS)
    assert (match.status, match.spine_ids) == ("found", [spine_id])


@pytest.mark.parametrize("wanted", ["Moby-Dick", "Pride and Prejudice", "Dune", "1984", "?!"])
def test_absent_books_are_not_seen(wanted):
    assert find_one(wanted, BOOKS).status == "not_seen"


def test_unclear_search_offers_choices():
    match = find_one("Good", BOOKS)
    assert match.status == "possible"
    assert set(match.spine_ids) == {4, 6}


def test_several_books_at_once():
    assert [m.status for m in find(["Anne Frank", "Dune"], BOOKS)] == ["found", "not_seen"]
