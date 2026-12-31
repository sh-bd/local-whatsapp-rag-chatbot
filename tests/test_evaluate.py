import json
from datetime import datetime
from pathlib import Path

import pytest

import src.evaluate as evaluate
from src.parser import Message, parse_chat
from src.qa import Chat

SAMPLES = Path(__file__).parent.parent / "sample_data"
TEXTS = ["Entry fee 3000 taka", "ok", "Match at 5:30", "bye"]
MSGS = [Message(datetime(2026, 8, 3, 19, i), "Arif", text) for i, text in enumerate(TEXTS)]
# Neighbouring chunks share a message, like the real ones
CHUNKS = [{"first": 0, "last": 1}, {"first": 1, "last": 2}, {"first": 2, "last": 3}]
CHAT = Chat(MSGS, CHUNKS, collection=None, keywords=None)


def case(answer, evidence="x"):
    return {"question": "q", "evidence": evidence, "answer": answer}


def test_ranks_of_all_methods(monkeypatch):
    # Only the date search puts chunk 0 first
    monkeypatch.setattr(evaluate, "search_all_ways", lambda chat, q: {"meaning": [1, 0], "keywords": [], "date": [0]})
    ranks = evaluate.check_retrieval(CHAT, case(["3000"], "entry FEE"))
    assert ranks == {"meaning": 2, "keywords": None, "no date": 2, "hybrid": 1}


def test_message_shared_by_two_chunks_counts_at_the_better_rank():
    positions = evaluate.evidence_positions(MSGS, "5:30")
    assert evaluate.rank_of_evidence(CHAT, [0, 2, 1], positions) == 2


def test_evidence_below_the_top_results_is_a_miss():
    ranking = [0] * evaluate.TOP_K + [2]
    assert evaluate.rank_of_evidence(CHAT, ranking, [3]) is None


def test_random_hit_chance(monkeypatch):
    monkeypatch.setattr(evaluate, "TOP_K", 1)
    assert evaluate.random_hit_chance(CHAT, case(["x"], "bye")) == pytest.approx(1 / 3)  # in 1 of 3 chunks
    assert evaluate.random_hit_chance(CHAT, case(["x"], "5:30")) == pytest.approx(2 / 3)  # in 2 of 3


def test_evidence_in_the_last_message_of_a_chunk():
    assert evaluate.rank_of_evidence(CHAT, [2], [3]) == 1


def test_hit_rate_and_mrr():
    ranks = [1, 2, None, 4]
    assert evaluate.hit_rate(ranks) == 0.75
    assert evaluate.mean_reciprocal_rank(ranks) == (1 + 0.5 + 0.25) / 4


@pytest.mark.parametrize("answer, expected, correct", [
    ("It costs 2500 taka.", ["2500"], True),
    ("It costs 12500 taka.", ["2500"], False),
    ("It costs 2,500 taka.", ["2500"], True),
    ("It costs 2500.50 taka.", ["2500"], False),
    ("It costs 2500.00 taka.", ["2500"], True),
    ("It costs 25000 taka.", ["2500"], False),
    ("It is 1.2500 km.", ["2500"], False),
    ("They need O negative blood.", ["O negative|O-negative"], True),
    ("On the 15th.", ["15"], True),
    ("It leaves at 10:30pm.", ["10:30"], True),
    ("It was inexpensive.", ["expensive"], False),
    ("On 8 Dec at 6:30 pm", ["8", "5"], False),  # every expected word is needed
    ("স্টল নম্বর ১৭", ["17"], True),
    ("On the ROOFTOP", ["roof|rooftop"], True),
    ("Someone paid (Arif, 2026-08-03).", ["Arif"], False),  # only the citation has the name
    ("Someone paid [Arif, 3 August].", ["Arif"], False),
    ("Someone paid (Arif, 03/08/26).", ["Arif"], False),
    ("On the 16th (Arif, Nov 25, 19:15).", ["15"], False),
    ("Arif paid (Arif, 2026-08-03).", ["Arif"], True),
    # Brackets that aren't citations stay
    ("A cottage (Bonolota, booked in 2026).", ["Bonolota"], True),
    ("A cottage (Bonolota, 2 separate rooms).", ["Bonolota"], True),
])
def test_expected_words(answer, expected, correct):
    assert evaluate.is_correct(answer, case(expected)) == correct


@pytest.mark.parametrize("answer, correct", [
    ("I couldn't find it in the chat.", True),
    ("I couldn\N{RIGHT SINGLE QUOTATION MARK}t find that.", True),
    ("The chat doesn't mention the password.", True),
    ("There is no mention of it.", True),
    ("The name isn't mentioned in the chat.", True),
    ("The chat does not say how old she is.", True),
    ("I don't know.", True),
    ("The chat never mentions it.", True),
    ("The excerpts do not state which team won.", True),
    ("Nothing in the chat mentions this.", True),
    ("The chat has no record of it.", True),
    ("No. The chat does not mention it.", True),
    ("চ্যাটে এটা পাইনি।", True),
    ("Sorry! I was unable to find it.", True),
    ("The question cannot be answered from the chat.", True),
    ("It is Paris. The chat does not mention it.", False),
    ("It is Paris.", False),
])
def test_refusals(answer, correct):
    assert evaluate.is_correct(answer, case([], None)) == correct


@pytest.mark.parametrize("bad", [
    {"question": "fee?"},  # missing keys
    case([], "3000"),  # no expected words
    case(["x"], ""),  # empty evidence
    case(["fee", ""], "3000"),  # empty word
    case(["fee|"], "3000"),  # empty alternative
    case([3000], "3000"),  # a number instead of text
    case(["x"], 3000),  # evidence that isn't text
    case("3000", "3000"),  # a string instead of a list
])
def test_bad_cases_are_rejected(tmp_path, bad):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([bad]))
    with pytest.raises(SystemExit):
        evaluate.load_cases(path)


@pytest.mark.parametrize("chat_file, questions_file", [
    ("sample_chat.txt", "sample_eval.json"),
    ("group_chat.txt", "group_eval.json"),
    ("group_chat.txt", "group_eval_heldout.json"),
])
def test_sample_evidence_is_in_exactly_one_message(chat_file, questions_file):
    messages = parse_chat((SAMPLES / chat_file).read_text(encoding="utf-8"))
    for c in evaluate.load_cases(SAMPLES / questions_file):
        if c["evidence"]:
            assert len(evaluate.evidence_positions(messages, c["evidence"])) == 1, c["question"]


def test_not_in_chat_questions_are_new_and_marked_unanswerable():
    cases = evaluate.load_cases(SAMPLES / "group_eval_not_in_chat.json")
    assert all(c["type"] == "not_in_chat" and c["evidence"] is None for c in cases)
    questions = [c["question"] for c in cases]
    for other in ["group_eval.json", "group_eval_heldout.json"]:
        questions += [c["question"] for c in evaluate.load_cases(SAMPLES / other)]
    assert len(set(questions)) == len(questions)  # no question is in two sets


def test_main_stops_when_evidence_is_not_in_the_chat(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate, "exit_if_not_ready", lambda: None)
    monkeypatch.setattr(evaluate, "load_chat", lambda path, data: CHAT)
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case(["1"], "never said")]))
    with pytest.raises(SystemExit, match="never said"):
        evaluate.main(path, path, with_answers=False)


def test_main_with_only_not_in_chat_questions(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(evaluate, "exit_if_not_ready", lambda: None)
    monkeypatch.setattr(evaluate, "load_chat", lambda path, data: CHAT)
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case([], None)]))
    evaluate.main(path, path, with_answers=False)
    assert "Hit@" not in capsys.readouterr().out


def test_main_prints_scores_per_type(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(evaluate, "exit_if_not_ready", lambda: None)
    monkeypatch.setattr(evaluate, "load_chat", lambda path, data: CHAT)
    monkeypatch.setattr(evaluate, "search_all_ways", lambda chat, q: {"meaning": [1, 0], "keywords": [0], "date": []})
    monkeypatch.setattr(evaluate, "answer_question", lambda chat, q: ("It was 3000.", []))
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([{"type": "exact", **case(["3000"], "3000")}, case([], None)]))
    evaluate.main(path, path, with_answers=True)
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["exact", "1", "100%", "/", "0.50", "100%", "/", "1.00"] + ["100%", "/", "1.00"] * 2 in lines
    assert ["exact", "1/1"] in lines and ["other", "0/1"] in lines and ["ALL", "1/2"] in lines
