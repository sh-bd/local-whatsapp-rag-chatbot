from datetime import datetime
from pathlib import Path

from streamlit.runtime.scriptrunner_utils.exceptions import StopException
from streamlit.testing.v1 import AppTest

import src.llm as llm
import src.qa as qa
import src.summarizer as summarizer
from app import safe_markdown
from src.parser import parse_chat
from src.qa import Chat

ROOT = Path(__file__).parent.parent
APP = str(ROOT / "app.py")
SAMPLE = ROOT / "sample_data" / "sample_chat.txt"

HIT = {
    "text": "[2026-11-03 18:40] Tanvir: Guesthouse is 2500 per night",
    "start": datetime(2026, 11, 3, 18, 40),
    "end": datetime(2026, 11, 3, 18, 40),
    "found_by": "meaning + keywords",
}


def fake_load_chat(file_name, data, on_progress=None):
    # Real parsing, no Ollama: enough for the UI
    from src.parser import read_export

    messages = parse_chat(read_export(file_name, data))
    if not messages:
        raise ValueError("No messages found. Is this a WhatsApp chat export?")
    return Chat(messages, chunks=[], collection=None, keywords=None)


def start_app(monkeypatch, answer=None, summary="## Overview\nA trip."):
    # The real app.py with Ollama replaced by fakes
    monkeypatch.setattr(llm, "setup_problem", lambda: None)
    monkeypatch.setattr(qa, "load_chat", fake_load_chat)
    monkeypatch.setattr(qa, "answer_question", answer or (lambda chat, q: ("2500 taka (Tanvir, 2026-11-03)", [HIT])))
    monkeypatch.setattr(summarizer, "summarize_chat", lambda messages, on_progress=None: summary)
    return AppTest.from_file(APP, default_timeout=10).run()


def upload(app, name, data):
    app.sidebar.file_uploader[0].set_value((name, data, "application/octet-stream")).run()


def all_text(app):
    return " ".join(m.value for m in app.markdown) + " " + " ".join(t.value for t in app.text)


# --- start page ---

def test_app_starts_and_asks_for_a_file(monkeypatch):
    app = start_app(monkeypatch)
    assert not app.exception
    assert "Upload an exported WhatsApp chat" in app.info[0].value


def test_app_explains_missing_ollama(monkeypatch):
    monkeypatch.setattr(llm, "setup_problem", lambda: "Can't reach Ollama.")
    app = AppTest.from_file(APP).run()
    assert "Can't reach Ollama" in app.error[0].value


# --- full flow with an upload ---

def test_upload_then_ask_a_question(monkeypatch):
    app = start_app(monkeypatch)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    assert not app.exception

    app.chat_input[0].set_value("How much is the guesthouse?").run()
    assert not app.exception
    text = all_text(app)
    assert "How much is the guesthouse?" in text
    assert "2500 taka" in text
    assert "found by meaning + keywords" in text
    assert not app.chat_input[0].disabled  # enabled again after answering


def test_model_failure_shows_message_not_traceback(monkeypatch):
    def broken(chat, question):
        raise ConnectionError("ollama died")

    app = start_app(monkeypatch, answer=broken)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    app.chat_input[0].set_value("Anything?").run()
    assert not app.exception
    assert any("stopped responding" in e.value for e in app.error)


def test_summary_tab(monkeypatch):
    app = start_app(monkeypatch)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    generate = [b for b in app.button if b.label == "Generate summary"][0]
    generate.click().run()
    assert not app.exception
    assert "A trip." in all_text(app)
    assert any(b.label == "Regenerate" for b in app.button)
    assert not any(b.label == "Generate summary" for b in app.button)


def test_corrupt_zip_shows_clear_error(monkeypatch):
    app = start_app(monkeypatch)
    upload(app, "chat.zip", b"this is not a zip")
    assert not app.exception
    assert "can't be opened" in app.error[0].value
    assert len(app.get("progress")) == 0  # no leftover progress bar


def test_new_chat_clears_old_questions(monkeypatch):
    app = start_app(monkeypatch)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    app.chat_input[0].set_value("How much is the guesthouse?").run()

    other = b"01/01/2026, 10:00 - A: a different chat"
    upload(app, "other.txt", other)
    assert "How much is the guesthouse?" not in all_text(app)


def test_stats_tab_numbers(monkeypatch):
    app = start_app(monkeypatch)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    assert app.metric[0].value == "25"  # messages
    assert app.metric[1].value == "3"  # participants


# --- safe markdown ---

def test_images_become_plain_links():
    # An image is loaded by the browser right away; a link only when clicked
    texts = ["![x](http://example.com/leak.png?chat=secret)", "![a[b]c](http://x)", "![foo]\n\n[foo]: http://x",
             "!![x](http://x)", "!!![x](http://x)"]
    for text in texts:
        assert "![" not in safe_markdown(text)


def test_dollar_signs_are_not_math():
    assert safe_markdown("$20 and $30") == "\\$20 and \\$30"


def test_busy_is_cleared_when_ollama_goes_down_mid_question(monkeypatch):
    app = start_app(monkeypatch)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())

    # Ollama disappears right as the question is sent
    monkeypatch.setattr(llm, "setup_problem", lambda: "Can't reach Ollama.")
    app.chat_input[0].set_value("Anything?").run()
    assert app.session_state.busy is False
    assert app.session_state.pending_question is None

    # Ollama is back: the inputs work again
    monkeypatch.setattr(llm, "setup_problem", lambda: None)
    app.run()
    assert not app.chat_input[0].disabled


def test_question_is_answered_once(monkeypatch):
    calls = []

    def counting_answer(chat, question):
        calls.append(question)
        return "ok", []

    app = start_app(monkeypatch, answer=counting_answer)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    app.chat_input[0].set_value("Once?").run()
    app.run()
    app.run()
    assert calls == ["Once?"]
    assert len(app.session_state.history) == 1


def test_inputs_disabled_while_answering(monkeypatch):
    def answer_then_stop(chat, question):
        # Stop the run right here, as if the user pressed Stop, to look at the page drawn while busy
        raise StopException()

    app = start_app(monkeypatch, answer=answer_then_stop)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    app.chat_input[0].set_value("Q?").run()
    assert app.chat_input[0].disabled
    assert [b for b in app.button if b.label == "Generate summary"][0].disabled
    assert app.session_state.busy is False  # cleaned up even though the run was stopped
    assert app.session_state.history == []

    app.run()  # next run: everything enabled again
    assert not app.chat_input[0].disabled


def test_summary_failure_shows_message(monkeypatch):
    app = start_app(monkeypatch)

    def broken(messages, on_progress=None):
        raise ConnectionError("ollama died")

    monkeypatch.setattr(summarizer, "summarize_chat", broken)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    [b for b in app.button if b.label == "Generate summary"][0].click().run()
    assert not app.exception
    assert any("stopped responding" in e.value for e in app.error)
    assert len(app.get("progress")) == 0
    assert not [b for b in app.button if b.label == "Generate summary"][0].disabled


def test_tabs_come_first_after_upload(monkeypatch):
    # The tabs must be the first element, so the next upload's progress bar replaces them
    def load_with_progress(file_name, data, on_progress=None):
        on_progress(1, 1)
        return fake_load_chat(file_name, data)

    app = start_app(monkeypatch)
    monkeypatch.setattr(qa, "load_chat", load_with_progress)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    assert not app.exception
    assert len(app.main.children) == 1
    assert len(app.get("progress")) == 0
