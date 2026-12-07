from datetime import datetime

import src.summarizer as summarizer
from src.parser import Message


def fake_llm(calls):
    # Replaces the real model: records each prompt and returns a short reply
    def ask(prompt, system=None):
        calls.append(prompt)
        return "notes"
    return ask


def make_messages(count):
    return [Message(datetime(2026, 11, 1, 10, i % 60), "Ali", "hello " * 20) for i in range(count)]


def test_short_chat_uses_one_call(monkeypatch):
    calls = []
    monkeypatch.setattr(summarizer, "ask_llm", fake_llm(calls))
    summarizer.summarize_chat(make_messages(5))
    assert len(calls) == 1


def test_long_chat_uses_map_reduce(monkeypatch):
    calls = []
    monkeypatch.setattr(summarizer, "ask_llm", fake_llm(calls))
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

    monkeypatch.setattr(summarizer, "ask_llm", slowly_shrinking_llm)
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

    monkeypatch.setattr(summarizer, "ask_llm", huge_llm)
    monkeypatch.setattr(summarizer, "CHUNK_CHARS", 1000)
    monkeypatch.setattr(summarizer, "NOTES_CHARS", 2000)

    summarizer.summarize_chat(make_messages(30))
    assert calls[-1].count("x") <= 2000


def test_empty_chat_does_not_crash(monkeypatch):
    calls = []
    monkeypatch.setattr(summarizer, "ask_llm", fake_llm(calls))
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
