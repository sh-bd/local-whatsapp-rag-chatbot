from datetime import datetime

import pytest

import src.qa as qa
import src.store as store
from src.chunker import format_message, search_chunks
from src.parser import Message


def make_messages(count):
    return [Message(datetime(2026, 11, 1, 10, i % 60), "Ali", f"message number {i}") for i in range(count)]


def fake_embed(texts, prefix):
    # Tiny fake vectors: texts mentioning "bus" point one way, the rest another
    return [[1.0, 0.0] if "bus" in t.lower() else [0.0, 1.0] for t in texts]


# --- chunking ---

def test_search_chunks_overlap():
    chunks = search_chunks(make_messages(30), max_chars=400, overlap=2)
    assert len(chunks) > 1
    first_lines = chunks[0]["text"].split("\n")
    second_lines = chunks[1]["text"].split("\n")
    assert second_lines[:2] == first_lines[-2:]  # last 2 messages are repeated


def test_search_chunks_cover_every_message():
    msgs = make_messages(20)
    chunks = search_chunks(msgs, max_chars=200, overlap=2)
    all_text = "\n".join(c["text"] for c in chunks)
    assert all(m.text in all_text for m in msgs)
    assert chunks[0]["start"] == msgs[0].time
    assert chunks[-1]["end"] == msgs[-1].time


def test_search_chunks_always_move_forward():
    # Overlap bigger than a chunk must not cause an endless loop
    chunks = search_chunks(make_messages(10), max_chars=10, overlap=5)
    assert len(chunks) == 10


# --- store ---

def test_index_and_search(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "embed", fake_embed)
    chunks = [
        {"text": "we take the bus at 10pm", "start": datetime(2026, 11, 5), "end": datetime(2026, 11, 5), "first": 1, "last": 1},
        {"text": "hotel costs 2500", "start": datetime(2026, 11, 3), "end": datetime(2026, 11, 3), "first": 0, "last": 0},
    ]
    collection = store.get_collection("chat_test", db_path=str(tmp_path))
    store.build_index(collection, chunks)

    hits = store.search(collection, "when is the bus?", k=1)
    assert hits[0]["text"] == "we take the bus at 10pm"
    assert hits[0]["start"] == datetime(2026, 11, 5)


def test_same_chat_is_not_indexed_twice(tmp_path, monkeypatch):
    calls = []

    def counting_embed(texts, prefix):
        calls.append(texts)
        return fake_embed(texts, prefix)

    monkeypatch.setattr(store, "embed", counting_embed)
    chunks = make_chunks(1)
    collection = store.get_collection("chat_test", db_path=str(tmp_path))
    store.build_index(collection, chunks)
    store.build_index(collection, chunks)
    assert len(calls) == 1


def test_chat_id_is_stable():
    assert store.make_chat_id("abc", "1500|3") == store.make_chat_id("abc", "1500|3")
    assert store.make_chat_id("abc", "1500|3") != store.make_chat_id("abd", "1500|3")
    # changed settings -> new index
    assert store.make_chat_id("abc", "1500|3") != store.make_chat_id("abc", "2000|3")


def make_chunks(count, word="chunk"):
    chunks = []
    for i in range(count):
        day = datetime(2026, 11, 1 + i % 28)
        chunks.append({"text": f"{word} {i}", "start": day, "end": day, "first": i, "last": i})
    return chunks


def test_unfinished_index_is_rebuilt_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "embed", fake_embed)
    collection = store.get_collection("chat_test", db_path=str(tmp_path))
    store.build_index(collection, make_chunks(10, "old"))

    store.build_index(collection, make_chunks(6, "new"))
    texts = collection.get()["documents"]
    assert len(texts) == 6
    assert all(t.startswith("new") for t in texts)


def test_batches_and_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "embed", fake_embed)
    collection = store.get_collection("chat_test", db_path=str(tmp_path))
    progress = []
    store.build_index(collection, make_chunks(70), lambda done, total: progress.append(done))

    assert progress == [32, 64, 70]
    assert sorted(collection.get()["ids"], key=int) == [str(i) for i in range(70)]


def test_search_returns_oldest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "embed", fake_embed)
    collection = store.get_collection("chat_test", db_path=str(tmp_path))
    store.build_index(collection, make_chunks(5))
    hits = store.search(collection, "anything", k=5)
    starts = [h["start"] for h in hits]
    assert starts == sorted(starts)


def test_search_on_empty_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "embed", fake_embed)
    collection = store.get_collection("chat_test", db_path=str(tmp_path))
    assert store.search(collection, "anything", k=5) == []
    assert store.search(collection, "anything", k=0) == []


def test_search_chunks_edge_cases():
    assert search_chunks([], max_chars=200, overlap=2) == []

    # One huge message is kept whole in its own chunk
    huge = [Message(datetime(2026, 11, 1), "Ali", "x" * 5000)]
    assert len(search_chunks(huge, max_chars=200, overlap=2)) == 1

    # Long messages: overlap is capped, so messages aren't stored many times
    long_msgs = [Message(datetime(2026, 11, 1), "Ali", "y" * 700) for _ in range(30)]
    assert len(search_chunks(long_msgs, max_chars=1500, overlap=3)) <= 20


def test_negative_overlap_is_rejected():
    with pytest.raises(ValueError):
        search_chunks(make_messages(5), max_chars=200, overlap=-1)


def test_load_chat_rejects_non_chat_file():
    with pytest.raises(ValueError, match="No messages"):
        qa.load_chat("notes.txt", b"just some notes, not a chat")


# --- question answering ---

def make_hit(first, last, distance=0.1):
    return {"text": "", "start": datetime(2026, 11, 5), "end": datetime(2026, 11, 5), "first": first, "last": last, "distance": distance}


def test_answer_uses_retrieved_excerpts(monkeypatch):
    messages = [Message(datetime(2026, 11, 5, 21, 12), "Rahim", "bus at 10:30pm")]
    hits = [make_hit(0, 0)]
    prompts = []

    def fake_llm(prompt, system):
        prompts.append(prompt)
        return "At 10:30pm (Rahim, 5 Nov 2026)"

    monkeypatch.setattr(qa, "search", lambda collection, question, k: hits)
    monkeypatch.setattr(qa, "ask_llm", fake_llm)

    answer, sources = qa.answer_question(None, messages, "When is the bus?")
    assert "[2026-11-05 21:12] Rahim: bus at 10:30pm" in prompts[0]
    assert "Question: When is the bus?" in prompts[0]
    assert sources == hits


def test_unrelated_question_skips_the_model(monkeypatch):
    prompts = []
    monkeypatch.setattr(qa, "search", lambda collection, question, k: [make_hit(0, 0, distance=0.9)])
    monkeypatch.setattr(qa, "ask_llm", lambda prompt, system: prompts.append(prompt))

    answer, sources = qa.answer_question(None, make_messages(1), "What is the capital of France?")
    assert answer == qa.NOT_FOUND
    assert sources == []
    assert prompts == []


def test_overlapping_chunks_give_each_message_once():
    msgs = make_messages(5)
    excerpts = qa.join_excerpts([make_hit(3, 4), make_hit(0, 3)], msgs)
    assert excerpts.split("\n") == [format_message(m) for m in msgs]


def test_multiline_messages_are_kept_whole():
    # The bug from review: de-duplicating by line dropped a repeated "Thanks" inside another message
    msgs = [
        Message(datetime(2026, 11, 1, 10, 0), "A", "list\nmilk\nThanks"),
        Message(datetime(2026, 11, 1, 10, 1), "B", "other\neggs\nThanks"),
    ]
    excerpts = qa.join_excerpts([make_hit(0, 1)], msgs)
    assert excerpts.count("Thanks") == 2


def test_search_chunks_record_message_positions():
    chunks = search_chunks(make_messages(30), max_chars=400, overlap=2)
    assert chunks[0]["first"] == 0
    assert chunks[-1]["last"] == 29
    assert chunks[1]["first"] == chunks[0]["last"] - 1  # 2 messages of overlap


def test_gap_between_far_apart_hits_is_marked():
    msgs = make_messages(10)
    excerpts = qa.join_excerpts([make_hit(0, 1), make_hit(5, 6)], msgs)
    assert excerpts.split("\n")[2] == "..."


def test_no_chunk_is_a_copy_of_the_previous_overlap():
    # Short messages followed by one huge message
    msgs = make_messages(20) + [Message(datetime(2026, 11, 2), "Ali", "z" * 3000)]
    chunks = search_chunks(msgs, max_chars=400, overlap=3)
    for previous, current in zip(chunks, chunks[1:]):
        assert current["last"] > previous["last"]  # every chunk adds at least one new message
