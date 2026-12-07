from datetime import datetime

import src.summarizer as summarizer
from src.parser import Message


def fake_llm(calls):
    # Replaces the real model: records each prompt and returns a short reply
    def ask(prompt, system=None):
        calls.append(prompt)
        return "notes"
    return ask


def patch_llm(monkeypatch, ask):
    # The notes calls and the streamed final call both go to the same fake
    def stream(prompt, system=None):
        yield ask(prompt, system)

    monkeypatch.setattr(summarizer, "ask_llm", ask)
    monkeypatch.setattr(summarizer, "stream_llm", stream)


def make_messages(count):
    return [Message(datetime(2026, 11, 1, 10, i % 60), "Ali", "hello " * 20) for i in range(count)]


def test_short_chat_uses_one_call(monkeypatch):
    calls = []
    patch_llm(monkeypatch, fake_llm(calls))
    summarizer.summarize_chat(make_messages(5))
    assert len(calls) == 1


def test_long_chat_uses_map_reduce(monkeypatch):
    calls = []
    patch_llm(monkeypatch, fake_llm(calls))
    monkeypatch.setattr(summarizer, "CHUNK_CHARS", 1000)

    progress = []
    summarizer.summarize_chat(make_messages(30), on_progress=lambda d, t: progress.append(d))

    # one notes call per chunk + one final call
    assert len(calls) == len(progress) + 1
    assert len(progress) > 1
    assert "Participants: Ali" in calls[-1]


def test_merge_loop_has_a_round_limit(monkeypatch):
    # The bug we hit on a real chat: merged notes stayed too long and the loop never ended
    calls = []

    def slowly_shrinking_llm(prompt, system=None):
        calls.append(prompt)
        return "x" * (600 - len(calls))  # shrinks by only 1 char per call

    patch_llm(monkeypatch, slowly_shrinking_llm)
    monkeypatch.setattr(summarizer, "CHUNK_CHARS", 1000)
    monkeypatch.setattr(summarizer, "NOTES_CHARS", 1000)

    summarizer.summarize_chat(make_messages(30))
    chunks = len(summarizer.chunk_messages(make_messages(30), 1000))
    # notes calls + at most MAX_MERGE_ROUNDS rounds of merges + 1 final call
    assert len(calls) <= chunks * (1 + summarizer.MAX_MERGE_ROUNDS) + 1


def test_final_prompt_is_never_too_long(monkeypatch):
    calls = []

    def huge_llm(prompt, system=None):
        calls.append(prompt)
        return "x" * 5000

    patch_llm(monkeypatch, huge_llm)
    monkeypatch.setattr(summarizer, "CHUNK_CHARS", 1000)
    monkeypatch.setattr(summarizer, "NOTES_CHARS", 2000)

    summarizer.summarize_chat(make_messages(30))
    assert calls[-1].count("x") <= 2000


def test_empty_chat_does_not_crash(monkeypatch):
    calls = []
    patch_llm(monkeypatch, fake_llm(calls))
    assert "No messages" in summarizer.summarize_chat([])
    assert calls == []


def test_chat_info():
    msgs = [
        Message(datetime(2026, 11, 1, 10, 0), "Nadia", "hi"),
        Message(datetime(2026, 11, 20, 10, 0), "Ali", "bye"),
    ]
    info = summarizer.chat_info(msgs)
    assert "Participants: Ali, Nadia" in info
    assert "01 Nov 2026 to 20 Nov 2026" in info
    assert "Messages: 2" in info


def test_summary_is_streamed_in_pieces(monkeypatch):
    monkeypatch.setattr(summarizer, "stream_llm", lambda prompt, system=None: iter(["## Over", "view\n", "A trip.\n"]))
    pieces = list(summarizer.stream_summary(make_messages(5)))
    assert pieces == ["## Over", "view\n", "A trip.\n"]
    assert summarizer.summarize_chat(make_messages(5)) == "## Overview\nA trip."


def test_notes_first_then_summary_is_read_lazily(monkeypatch):
    events = []

    def ask(prompt, system=None):
        events.append("notes")
        return "notes"

    def stream(prompt, system=None):
        events.append("final")
        yield "summary"

    monkeypatch.setattr(summarizer, "ask_llm", ask)
    monkeypatch.setattr(summarizer, "stream_llm", stream)
    monkeypatch.setattr(summarizer, "CHUNK_CHARS", 1000)

    pieces = summarizer.stream_summary(make_messages(30))
    assert "notes" in events and "final" not in events  # notes are done, the final call hasn't started
    assert next(pieces) == "summary"
    assert events[-1] == "final"
