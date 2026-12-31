from datetime import datetime

import pytest

from src.date_search import chunks_on_date, find_date
from src.parser import Message


@pytest.mark.parametrize("question, date", [
    ("What happened on 21 August?", (8, 21)),
    ("What happened on August 21st, 2026?", (8, 21)),
    ("the 3rd of oct", (10, 3)),
    ("22 september e jisan ki bollo?", (9, 22)),
    ("October er 9 tarikh ki hoisilo?", (10, 9)),
    ("৯ অক্টোবর কী হয়েছিল?", (10, 9)),
    ("২১শে সেপ্টেম্বরের খবর কী?", (9, 21)),
    ("5 \u099c\u09be\u09a8\u09c1\u09df\u09be\u09b0\u09bf", (1, 5)),  # one-character form of "য়"
    ("5 জানুয়ারি", (1, 5)),
    ("9 tarikh october e ki holo?", (10, 9)),
    ("২১ শে ফেব্রুয়ারিতে কী ছিল?", (2, 21)),
    ("৫ মের খবর", (5, 5)),
    ("৫ জুনের খবর", (6, 5)),
    ("৫ জুলাইয়ের খবর", (7, 5)),
    ("৫ অক্টো\N{ZERO WIDTH NON-JOINER}বর", (10, 5)),  # invisible joiner inside the word
    ("What did they buy in October?", None),  # no day
    # A number near the month that isn't the day
    ("october e 5 hajar taka ke dilo?", None),
    ("5 jon october e ki korlo?", None),
    ("mar 2 ta", None),
    ("amar mayer 2 ta bhai ache", None),
    ("ke jane 5 ta kokhon", None),
    ("5 marching bands", None),
    ("Is 45 August a date?", None),
    ("Who bought 2 separate tickets?", None),  # "sep" is only a month as a whole word
    ("৫ মেয়ে কোথায়?", None),  # "মে" is only a month as a whole word
    ("How much is the room?", None),
])
def test_find_date(question, date):
    assert find_date(question) == date


def test_chunks_on_date():
    days = [1, 2, 2, 3]
    messages = [Message(datetime(2026, 10, day, 9), "Arif", "hi") for day in days]
    chunks = [{"first": 0, "last": 1}, {"first": 1, "last": 2}, {"first": 2, "last": 3}, {"first": 3, "last": 3}]
    assert chunks_on_date(messages, chunks, (10, 2)) == [0, 1, 2]
    assert chunks_on_date(messages, chunks, (10, 9)) == []
