from datetime import datetime
from pathlib import Path

import streamlit as st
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


def fake_stream_answer(chat, question):
    # Like the model: the answer arrives in pieces
    return iter(["\n2500 taka ", "(Tanvir, ", "2026-11-03)\n"]), [HIT]  # the model adds spaces/newlines at the ends


def fake_stream_summary(messages, on_progress=None):
    return iter(["## Overview\n", "A trip."])


def start_app(monkeypatch, answer=fake_stream_answer):
    # The real app.py with Ollama replaced by fakes
    monkeypatch.setattr(llm, "setup_problem", lambda: None)
    monkeypatch.setattr(qa, "load_chat", fake_load_chat)
    monkeypatch.setattr(qa, "stream_answer", answer)
    monkeypatch.setattr(summarizer, "stream_summary", fake_stream_summary)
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
    assert "2500 taka (Tanvir, 2026-11-03)" in text  # all pieces joined
    assert app.session_state.history[0]["answer"] == "2500 taka (Tanvir, 2026-11-03)"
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
        return iter(["ok"]), []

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
    assert app.session_state.busy is False  # cleared before the model started
    assert app.session_state.history[0]["stopped"]

    app.run()  # next run: everything enabled again
    assert not app.chat_input[0].disabled


def test_summary_failure_shows_message(monkeypatch):
    app = start_app(monkeypatch)

    def broken(messages, on_progress=None):
        raise ConnectionError("ollama died")

    monkeypatch.setattr(summarizer, "stream_summary", broken)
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


def test_failure_while_writing_shows_message(monkeypatch):
    def breaks_midway(chat, question):
        def pieces():
            yield "The bus "
            raise ConnectionError("ollama died")

        return pieces(), [HIT]

    app = start_app(monkeypatch, answer=breaks_midway)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    app.chat_input[0].set_value("When?").run()
    assert not app.exception
    assert any("stopped responding" in e.value for e in app.error)
    assert app.session_state.history[0]["failed"]
    assert not app.chat_input[0].disabled


def test_image_split_across_pieces_is_never_shown(monkeypatch):
    def image_in_pieces(chat, question):
        def pieces():
            yield "!"
            yield "[x](http://example.com/leak.png)"
            raise StopException()  # freeze the page mid-stream to look at what is on screen

        return pieces(), []

    app = start_app(monkeypatch, answer=image_in_pieces)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    app.chat_input[0].set_value("Q?").run()
    assert any("leak.png" in m.value for m in app.markdown)  # the text is on screen...
    assert not any("![" in m.value for m in app.markdown)  # ...but only as a link


def test_failure_while_summary_is_written(monkeypatch):
    def breaks_midway(messages, on_progress=None):
        def pieces():
            yield "## Overview\n"
            raise ConnectionError("ollama died")

        return pieces()

    app = start_app(monkeypatch)
    monkeypatch.setattr(summarizer, "stream_summary", breaks_midway)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    [b for b in app.button if b.label == "Generate summary"][0].click().run()
    assert not app.exception
    assert any("stopped responding" in e.value for e in app.error)
    assert len(app.get("progress")) == 0
    assert app.session_state.summary is None
    assert not [b for b in app.button if b.label == "Generate summary"][0].disabled


def test_old_summary_is_hidden_while_regenerating(monkeypatch):
    def new_summary(messages, on_progress=None):
        def pieces():
            yield "New summary"
            raise StopException()  # freeze the page mid-stream to look at what is on screen

        return pieces()

    app = start_app(monkeypatch)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    [b for b in app.button if b.label == "Generate summary"][0].click().run()
    assert "A trip." in all_text(app)

    monkeypatch.setattr(summarizer, "stream_summary", new_summary)
    [b for b in app.button if b.label == "Regenerate"][0].click().run()
    assert "New summary" in all_text(app)
    assert "A trip." not in all_text(app)


def stop_after(*texts):
    # A fake answer that writes some pieces, then the run ends as if Stop was clicked
    def answer(chat, question):
        def pieces():
            yield from texts
            raise StopException()

        return pieces(), [HIT]

    return answer


def test_stop_keeps_the_answer_written_so_far(monkeypatch):
    app = start_app(monkeypatch, answer=stop_after("2500 ", "taka"))
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    app.chat_input[0].set_value("How much?").run()
    assert any(b.label == "⏹ Stop" for b in app.button)  # shown while the model writes

    app.run()  # the rerun the Stop click starts
    turn = app.session_state.history[0]
    assert turn["answer"] == "2500 taka"
    assert turn["stopped"] and not turn["failed"]
    assert turn["hits"] == [HIT]
    assert "Stopped" in " ".join(c.value for c in app.caption)
    assert not any(b.label == "⏹ Stop" for b in app.button)
    assert not app.chat_input[0].disabled


def test_finished_answer_is_not_marked_stopped(monkeypatch):
    app = start_app(monkeypatch)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    app.chat_input[0].set_value("How much?").run()
    assert not app.session_state.history[0]["stopped"]
    assert "Stopped" not in " ".join(c.value for c in app.caption)


def test_stopped_summary_brings_back_the_old_one(monkeypatch):
    def stopped_summary(messages, on_progress=None):
        def pieces():
            yield "Half a new"
            raise StopException()

        return pieces()

    app = start_app(monkeypatch)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    [b for b in app.button if b.label == "Generate summary"][0].click().run()

    monkeypatch.setattr(summarizer, "stream_summary", stopped_summary)
    [b for b in app.button if b.label == "Regenerate"][0].click().run()
    assert any(b.label == "⏹ Stop" for b in app.button)

    app.run()
    assert app.session_state.summary == "## Overview\nA trip."
    assert app.session_state.summary_error is None
    assert "A trip." in all_text(app)
    assert "Half a new" not in all_text(app)
    assert not [b for b in app.button if b.label == "Regenerate"][0].disabled


def test_stop_before_the_first_word(monkeypatch):
    app = start_app(monkeypatch, answer=stop_after())
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    app.chat_input[0].set_value("How much?").run()
    app.run()
    turn = app.session_state.history[0]
    assert turn["answer"] == "" and turn["stopped"]
    assert len(app.chat_message) == 2  # the question and the stopped reply
    assert all(m.value for m in app.chat_message[1].markdown)  # no empty answer bubble (only the sources)
    assert "Stopped" in " ".join(c.value for c in app.caption)


def test_job_is_cleared_before_the_model_starts(monkeypatch):
    # After a Stop click in the browser, the stopped run can't change session_state any more,
    # so the job must already be cleared when the model starts, or the next run would redo it
    seen = []

    def look_at_state(chat, question):
        seen.append((st.session_state.busy, st.session_state.pending_question))
        return iter(["ok"]), []

    app = start_app(monkeypatch, answer=look_at_state)
    upload(app, "sample_chat.txt", SAMPLE.read_bytes())
    app.chat_input[0].set_value("Q1").run()
    app.run()
    assert seen == [(False, None)]  # cleared before the model started, and answered once
