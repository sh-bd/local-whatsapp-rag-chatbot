from datetime import datetime

import pytest

import src.evaluate as evaluate
from src.parser import Message
from src.qa import Chat

MSGS = [Message(datetime(2026, 11, 16, 14, 38), "Nasim", "Registration 6400 taka laglo")]
HIT = {"first": 0, "last": 0}
CHAT = Chat(MSGS, chunks=[], collection=None, keywords=None)


def test_retrieval_passes_when_evidence_is_found(monkeypatch):
    monkeypatch.setattr(evaluate, "find_relevant_chunks", lambda chat, q: [HIT])
    assert evaluate.check_retrieval(CHAT, {"question": "fee?", "evidence": "6400 TAKA"})


def test_retrieval_fails_when_nothing_found(monkeypatch):
    monkeypatch.setattr(evaluate, "find_relevant_chunks", lambda chat, q: [])
    assert not evaluate.check_retrieval(CHAT, {"question": "fee?", "evidence": "6400 taka"})


def test_answer_needs_every_expected_word(monkeypatch):
    monkeypatch.setattr(evaluate, "answer_question", lambda chat, q: ("On 8 Dec at 6:30 pm", []))
    passed, _ = evaluate.check_answer(CHAT, {"question": "when?", "evidence": "x", "answer": ["8", "5"]})
    assert not passed


def test_not_found_question_passes_on_refusal(monkeypatch):
    monkeypatch.setattr(evaluate, "answer_question", lambda chat, q: ("I couldn't find it in the chat.", []))
    passed, _ = evaluate.check_answer(CHAT, {"question": "CGPA?", "evidence": None, "answer": []})
    assert passed


def test_curly_apostrophe_counts_as_refusal(monkeypatch):
    monkeypatch.setattr(evaluate, "answer_question", lambda chat, q: ("I couldn\N{RIGHT SINGLE QUOTATION MARK}t find that.", []))
    passed, _ = evaluate.check_answer(CHAT, {"question": "CGPA?", "evidence": None, "answer": []})
    assert passed


def test_case_without_expected_words_is_rejected(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text('[{"question": "fee?", "evidence": "6400", "answer": []}]')
    with pytest.raises(SystemExit):
        evaluate.load_cases(path)


def test_case_with_missing_key_is_rejected(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text('[{"question": "fee?"}]')
    with pytest.raises(SystemExit):
        evaluate.load_cases(path)


def test_empty_evidence_and_string_answer_are_rejected(tmp_path):
    for bad in ['[{"question": "q", "evidence": "", "answer": ["x"]}]',
                '[{"question": "q", "evidence": "6400", "answer": "6400"}]']:
        path = tmp_path / "cases.json"
        path.write_text(bad)
        with pytest.raises(SystemExit):
            evaluate.load_cases(path)
