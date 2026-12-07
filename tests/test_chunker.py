from datetime import datetime

from src.chunker import chunk_messages, format_message, group_texts
from src.parser import Message


def make_messages(count):
    return [Message(datetime(2026, 11, 1, 10, i), "Ali", f"message {i}") for i in range(count)]


def test_format_message():
    msg = Message(datetime(2026, 11, 3, 18, 40), "Tanvir", "hello")
    assert format_message(msg) == "[2026-11-03 18:40] Tanvir: hello"


def test_everything_fits_in_one_chunk():
    assert len(chunk_messages(make_messages(5), max_chars=10_000)) == 1


def test_chunks_respect_max_size():
    chunks = chunk_messages(make_messages(50), max_chars=200)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_no_message_is_lost_or_split():
    msgs = make_messages(50)
    chunks = chunk_messages(msgs, max_chars=200)
    lines = "\n".join(chunks).split("\n")
    assert lines == [format_message(m) for m in msgs]


def test_long_text_gets_its_own_block():
    # A text bigger than max_chars is kept whole, not cut
    blocks = group_texts(["short", "x" * 50, "short"], max_chars=20)
    assert blocks == ["short", "x" * 50, "short"]
