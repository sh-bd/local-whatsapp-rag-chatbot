from datetime import datetime

import pytest

import src.qa as qa
import src.store as store
from src.chunker import format_message, search_chunks
from src.parser import Message


def make_messages(count):
    return [Message(datetime(2026, 11, 1, 10, i % 60), "Ali", f"message number {i}") for i in range(count)]


def fake_embed(texts):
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

    hits = store.search(collection, "when is the bus?", k=2)
    position, distance = hits[0]
    assert position == 0  # the bus chunk is first in the chunk list
    assert distance < hits[1][1]  # and closer than the hotel chunk


def test_same_chat_is_not_indexed_twice(tmp_path, monkeypatch):
    calls = []

    def counting_embed(texts):
        calls.append(texts)
        return fake_embed(texts)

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


def test_search_returns_closest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "embed", fake_embed)
    collection = store.get_collection("chat_test", db_path=str(tmp_path))
    store.build_index(collection, make_chunks(5) + [{"text": "bus", "start": None, "end": None, "first": 5, "last": 5}])
    hits = store.search(collection, "bus?", k=6)
    assert hits[0][0] == 5  # the only bus chunk comes first
    distances = [d for p, d in hits]
    assert distances == sorted(distances)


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
        yield "\nAt 10:30pm "  # the answer arrives in pieces, with whitespace at the ends
        yield "(Rahim, 5 Nov 2026)\n"

    monkeypatch.setattr(qa, "find_relevant_chunks", lambda chat, question: hits)
    monkeypatch.setattr(qa, "stream_llm", fake_llm)

    chat = qa.Chat(messages, chunks=[], collection=None, keywords=None)
    answer, sources = qa.answer_question(chat, "When is the bus?")
    assert answer == "At 10:30pm (Rahim, 5 Nov 2026)"
    assert "[2026-11-05 21:12] Rahim: bus at 10:30pm" in prompts[0]
    assert "Question: When is the bus?" in prompts[0]
    assert sources == hits


def test_unrelated_question_skips_the_model(monkeypatch):
    prompts = []
    monkeypatch.setattr(qa, "find_relevant_chunks", lambda chat, question: [])
    monkeypatch.setattr(qa, "stream_llm", lambda prompt, system: prompts.append(prompt))

    chat = qa.Chat(make_messages(1), chunks=[], collection=None, keywords=None)
    answer, sources = qa.answer_question(chat, "What is the capital of France?")
    assert answer == qa.NOT_FOUND
    assert sources == []
    assert prompts == []


@pytest.mark.parametrize("text, greeting", [
    ("hye", True),
    ("Hiii!", True),
    ("Hellooo there", True),
    ("hey bhai", True),
    ("Assalamu alaikum", True),
    ("আসসালামু আলাইকুম", True),
    ("হ্যালো", True),
    ("hi, when is the bus?", False),
    ("bhai", False),  # not a greeting by itself
    ("Who said hello first?", False),
    ("👋", False),
    ("", False),
])
def test_greetings(text, greeting):
    assert qa.is_greeting(text) == greeting


def test_greeting_skips_the_search_and_the_model(monkeypatch):
    calls = []
    monkeypatch.setattr(qa, "find_relevant_chunks", lambda chat, question: calls.append(question))
    monkeypatch.setattr(qa, "stream_llm", lambda prompt, system: calls.append(prompt))
    chat = qa.Chat(make_messages(1), chunks=[], collection=None, keywords=None)
    assert qa.answer_question(chat, "hye") == (qa.GREETING, [])
    assert calls == []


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


# --- hybrid search ---

def test_combine_rankings_prefers_chunks_found_by_both():
    by_meaning = [1, 2, 3]
    by_keywords = [3, 4]
    assert qa.combine_rankings([by_meaning, by_keywords])[0] == 3


def test_combine_rankings_with_one_empty_list():
    assert qa.combine_rankings([[], [7, 2]]) == [7, 2]


def make_chat(texts, monkeypatch, distances):
    # A chat whose chunks are the given texts; semantic search returns the given distances
    msgs = [Message(datetime(2026, 11, 1, 10, i), "Ali", t) for i, t in enumerate(texts)]
    chunks = []
    for i, m in enumerate(msgs):
        chunks.append({"text": m.text, "start": m.time, "end": m.time, "first": i, "last": i})
    keywords = qa.KeywordIndex([qa.keyword_text(msgs, c) for c in chunks])
    monkeypatch.setattr(qa, "search", lambda collection, question, k: list(enumerate(distances)))
    return qa.Chat(msgs, chunks, collection=None, keywords=keywords)


def test_keyword_match_is_found_even_when_meaning_misses(monkeypatch):
    # Like the real Banglish case: embeddings rank the right chunk last, keywords find it
    texts = ["kal dekha hobe", "ki obostha", "tmr presentation 8 tarikh bikale", "accha thik ase"]
    chat = make_chat(texts, monkeypatch, distances=[0.3, 0.3, 0.5, 0.3])
    hits = qa.find_relevant_chunks(chat, "When is the presentation?")
    found = [h for h in hits if "presentation" in h["text"]]
    assert found and "keywords" in found[0]["found_by"]


def test_far_chunks_without_keywords_are_dropped(monkeypatch):
    chat = make_chat(["hello", "bye"], monkeypatch, distances=[0.9, 0.9])
    assert qa.find_relevant_chunks(chat, "capital of France?") == []


def test_distance_limit_fits_the_embedding_model(monkeypatch):
    # Right answers were measured up to about 0.7, and clearly unrelated text around 0.8
    chat = make_chat(["hello", "bye"], monkeypatch, distances=[0.7, 0.8])
    assert [h["text"] for h in qa.find_relevant_chunks(chat, "greeting?")] == ["hello"]


def test_hits_come_back_in_chat_order(monkeypatch):
    chat = make_chat(["a1", "b2", "c3"], monkeypatch, distances=[0.4, 0.2, 0.3])
    hits = qa.find_relevant_chunks(chat, "anything")
    assert [h["first"] for h in hits] == sorted(h["first"] for h in hits)


def test_keyword_text_has_no_timestamps():
    msgs = [Message(datetime(2026, 11, 1, 10, 0), "Ali", "hi there")]
    assert qa.keyword_text(msgs, {"first": 0, "last": 0}) == "Ali hi there"


def test_only_top_k_chunks_are_kept(monkeypatch):
    texts = [f"bus {i}" for i in range(12)]
    chat = make_chat(texts, monkeypatch, distances=[0.3] * 12)
    assert len(qa.find_relevant_chunks(chat, "bus")) == qa.TOP_K


def test_found_by_labels(monkeypatch):
    texts = ["overleaf premium", "kal dekha hobe", "ok", "hmm"]
    chat = make_chat(texts, monkeypatch, distances=[0.3, 0.3, 0.9, 0.9])
    labels = {h["text"]: h["found_by"] for h in qa.find_relevant_chunks(chat, "overleaf")}
    assert labels["overleaf premium"] == "meaning + keywords"
    assert labels["kal dekha hobe"] == "meaning"


def test_date_in_question_finds_that_day(monkeypatch):
    # Neither meaning nor keywords find the message sent on that day
    chat = make_chat([f"text {i}" for i in range(10)], monkeypatch, distances=[0.3] * 9 + [0.9])
    chat.messages[9].time = datetime(2026, 9, 22, 11, 48)
    assert "text 9" not in [h["text"] for h in qa.find_relevant_chunks(chat, "what happened?")]
    hits = qa.find_relevant_chunks(chat, "what happened on 22 September?")
    assert [h["found_by"] for h in hits if h["text"] == "text 9"] == ["date"]


def test_chunks_of_a_day_are_ordered_by_meaning(monkeypatch):
    chat = make_chat(["a", "b", "c", "d"], monkeypatch, distances=[])
    assert qa.search_by_date(chat, "1 November?", by_meaning=[2, 0]) == [2, 0, 1, 3]
    assert qa.search_by_date(chat, "no date here", by_meaning=[2, 0]) == []


def test_question_gets_the_model_instruction(tmp_path, monkeypatch):
    embedded = []

    def recording_embed(texts):
        embedded.extend(texts)
        return fake_embed(texts)

    monkeypatch.setattr(store, "embed", recording_embed)
    collection = store.get_collection("chat_test", db_path=str(tmp_path))
    store.build_index(collection, make_chunks(1))
    store.search(collection, "bus?", k=1)
    assert embedded == ["chunk 0", store.QUESTION_PREFIX + "bus?"]


def test_equal_rank_totals_keep_chat_order():
    assert qa.combine_rankings([[3, 1], [1, 3]]) == [1, 3]


def test_model_starts_only_when_the_answer_is_read(monkeypatch):
    # stream_answer returns right after the search, so the UI can show pieces as they arrive
    started = []

    def fake_llm(prompt, system):
        started.append(prompt)
        yield "piece"

    monkeypatch.setattr(qa, "find_relevant_chunks", lambda chat, question: [make_hit(0, 0)])
    monkeypatch.setattr(qa, "stream_llm", fake_llm)

    chat = qa.Chat(make_messages(1), chunks=[], collection=None, keywords=None)
    pieces, hits = qa.stream_answer(chat, "Q?")
    assert started == []
    assert next(pieces) == "piece"
    assert len(started) == 1
