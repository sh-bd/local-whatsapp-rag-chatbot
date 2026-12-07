import hashlib
import re

import pandas as pd
import streamlit as st

from src.llm import CHAT_MODEL, EMBED_MODEL, setup_problem
from src.qa import load_chat, stream_answer
from src.stats import chat_stats
from src.summarizer import stream_summary

BAR_COLOR = "#257de0"  # one color for every single-series chart
MAX_PEOPLE_IN_CHART = 15

MODEL_ERROR = "The local model stopped responding. Check that Ollama is running, then try again."


def safe_markdown(text):
    # Model output is shown as Markdown. An image "![..](url)" would make the browser load the URL
    # (which could leak chat text), so "![" (and "!![" etc.) becomes "[": at most a link that must be clicked.
    # "$" is escaped so "$20 and $30" isn't shown as a math formula.
    text = re.sub(r"!+\[", "[", text)
    return text.replace("$", "\\$")


def show_stream(pieces, turn=None):
    # Shows the model's text while it is written, with a cursor at the end. safe_markdown runs on
    # the whole text every time, so "!" and "[" arriving in separate pieces can't form an image.
    # If a chat turn is given, its answer grows with the text, so a stopped answer keeps what was written.
    box = st.empty()
    box.caption("Thinking...")  # until the first piece arrives
    text = ""
    for piece in pieces:
        text += piece
        if turn is not None:
            turn["answer"] = text.strip()
        box.markdown(safe_markdown(text) + " ▌")
    box.markdown(safe_markdown(text))
    return text.strip()


def init_state():
    # Values that must survive Streamlit's reruns (it reruns this file on every click)
    st.session_state.setdefault("history", [])  # earlier questions and answers
    st.session_state.setdefault("summary", None)
    st.session_state.setdefault("summary_error", None)
    st.session_state.setdefault("pending_question", None)  # question waiting to be answered
    st.session_state.setdefault("summary_requested", False)
    st.session_state.setdefault("busy", False)  # True while the model works: inputs are disabled


def submit_question():
    # Runs when Enter is pressed, before the rerun, so the rerun already shows inputs disabled
    st.session_state.pending_question = st.session_state.question_box
    st.session_state.busy = True


def request_summary():
    st.session_state.summary_requested = True
    st.session_state.summary_error = None
    st.session_state.busy = True


def load_uploaded_chat(uploaded):
    data = uploaded.getvalue()
    file_id = hashlib.sha256(data).hexdigest()
    if st.session_state.get("file_id") == file_id:
        return st.session_state.chat  # already loaded in an earlier rerun

    # The bar is the first element on the page, so it replaces the old tabs while indexing
    progress = st.progress(0.0, text="Reading and indexing the chat...")

    def show_progress(done, total):
        progress.progress(done / total, text=f"Indexing the chat... {done}/{total} chunks")

    try:
        chat = load_chat(uploaded.name, data, show_progress)
    finally:
        progress.empty()  # remove the bar even when loading fails

    # A new chat: forget the previous chat's questions and summary
    st.session_state.file_id = file_id
    st.session_state.chat = chat
    st.session_state.history = []
    st.session_state.summary = None
    st.session_state.summary_error = None
    # Start over so the tabs are drawn first again (not after the emptied progress bar);
    # then the next upload's progress bar can replace them
    st.rerun()


def show_sources(hits):
    with st.expander(f"Sources ({len(hits)})"):
        for h in hits:
            period = f"{h['start']:%d %b %Y %H:%M} - {h['end']:%d %b %Y %H:%M}"
            st.markdown(f"**{period}** · found by {h['found_by']}")
            st.text(h["text"])  # plain text: chat content is never rendered as Markdown


def show_turn(turn):
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        if turn["failed"]:
            st.error(turn["answer"])
        elif turn["answer"]:  # empty if stopped before the first word
            st.markdown(safe_markdown(turn["answer"]))
        if turn["stopped"]:
            st.caption("⏹ Stopped")
        if turn["hits"]:
            show_sources(turn["hits"])


def clear_work():
    # Forget unfinished work so the inputs are never stuck disabled
    st.session_state.pending_question = None
    st.session_state.summary_requested = False
    st.session_state.busy = False


def ask_tab():
    # Draws the conversation; returns an empty space where a new answer will be written
    st.caption("Answers come only from the chat and cite the messages they used.")
    for turn in st.session_state.history:
        show_turn(turn)
    answer_space = st.container()
    st.chat_input(
        "Ask anything about this chat",
        key="question_box",
        on_submit=submit_question,
        disabled=st.session_state.busy,
    )
    return answer_space


def summary_tab():
    # Draws the summary (or its button); returns an empty space for the progress bar
    if st.session_state.summary_error:
        st.error(st.session_state.summary_error)

    if st.session_state.summary_requested:
        return st.container()  # the new summary is written here; the old one would push it out of view

    if st.session_state.summary is None:
        st.write("A structured summary of the whole chat: overview, topics, timeline, decisions and who said what.")
        st.button("Generate summary", type="primary", on_click=request_summary, disabled=st.session_state.busy)
    else:
        st.markdown(safe_markdown(st.session_state.summary))
        st.button("Regenerate", on_click=request_summary, disabled=st.session_state.busy)
    return st.container()


def answer_pending_question(chat, question, space):
    # Saved before the model starts and filled in while it writes. "stopped" stays True
    # unless the answer is finished, so a stopped run leaves a turn marked as stopped.
    turn = {"question": question, "answer": "", "hits": [], "failed": False, "stopped": True}
    st.session_state.history.append(turn)

    with space:
        with st.chat_message("user"):
            st.text(question)
        reply = st.chat_message("assistant")
        # Streamlit ends the running script when any button is clicked; all other inputs are disabled
        # while the model works, so this is the one way to end the run (and the model's stream with it)
        st.button("⏹ Stop", key="stop_answer", help="Stop the model. The text written so far is kept.")
        with reply:
            try:
                with st.spinner("Searching the chat..."):
                    pieces, turn["hits"] = stream_answer(chat, question)
                show_stream(pieces, turn)
                turn["stopped"] = False
            except Exception:  # Ollama stopped, before or while writing
                turn.update(answer=MODEL_ERROR, hits=[], failed=True, stopped=False)


def write_summary(chat, space):
    with space:
        st.caption("You can switch tabs while the summary is written.")
        # Stopping cancels the summary (a half summary isn't useful); any earlier summary comes back.
        # While notes are taken, Streamlit can only stop between parts, so it may take a moment.
        st.button("⏹ Stop", key="stop_summary", help="Cancel this summary (after the part being read).")
        progress = st.progress(0.0, text="Reading the chat...")

        def show_progress(done, total):
            progress.progress(done / total, text=f"Taking notes... part {done}/{total}")

        try:
            with st.spinner("Taking notes on the chat (long chats take a few minutes)..."):
                pieces = stream_summary(chat.messages, show_progress)
            progress.empty()  # notes are done; now the summary appears as it is written
            st.session_state.summary = show_stream(pieces)
        except Exception:
            progress.empty()
            st.session_state.summary_error = MODEL_ERROR


def stats_tab(chat):
    stats = chat_stats(chat.messages)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Messages", f"{stats['total']:,}")
    col2.metric("Participants", len(stats["per_person"]))
    col3.metric("Active days", stats["active_days"])
    col4.metric(f"Busiest day ({stats['busiest_count']} messages)", f"{stats['busiest_day']:%d %b %Y}")
    st.caption(f"From {stats['first']:%d %b %Y} to {stats['last']:%d %b %Y}")

    people = pd.DataFrame(stats["per_person"], columns=["person", "messages"])
    months = pd.DataFrame(stats["per_month"], columns=["month", "messages"])
    hours = pd.DataFrame(stats["per_hour"], columns=["hour", "messages"])

    # Big group chats: show the most active people only, with room for every name
    top_people = people.head(MAX_PEOPLE_IN_CHART)
    if len(people) > MAX_PEOPLE_IN_CHART:
        st.subheader(f"Messages per person (top {MAX_PEOPLE_IN_CHART})")
    else:
        st.subheader("Messages per person")
    chart_height = 60 + 30 * len(top_people)
    st.bar_chart(
        top_people, x="person", y="messages", color=BAR_COLOR, horizontal=True, sort="-messages", height=chart_height
    )

    st.subheader("Messages per month")
    st.bar_chart(months, x="month", y="messages", color=BAR_COLOR, sort=False)

    st.subheader("Messages by hour of day")
    st.bar_chart(hours, x="hour", y="messages", color=BAR_COLOR, sort=False)

    with st.expander("Show the numbers as tables"):
        st.dataframe(people, hide_index=True)
        st.dataframe(months, hide_index=True)
        st.dataframe(hours, hide_index=True)


def main():
    st.set_page_config(page_title="Local WhatsApp Chatbot", page_icon="💬", layout="wide")
    init_state()

    with st.sidebar:
        st.title("💬 Local WhatsApp Chatbot")
        st.write("Summarize and ask questions about an exported WhatsApp chat.")
        uploaded = st.file_uploader(
            "Exported chat (.zip or .txt)", type=["zip", "txt"], disabled=st.session_state.busy
        )
        st.caption("🔒 Runs 100% on this computer. Your chat never leaves it.")
        st.caption(f"Models: `{CHAT_MODEL}` (answers), `{EMBED_MODEL}` (search)")
        with st.expander("How do I export a chat?"):
            st.write("WhatsApp → open the chat → ⋮ or the contact name → **Export chat** → **Without media**.")

    problem = setup_problem()
    if problem:
        clear_work()
        st.error(problem)
        return

    if uploaded is None:
        clear_work()
        st.info("👈 Upload an exported WhatsApp chat to start.")
        return

    try:
        chat = load_uploaded_chat(uploaded)
    except ValueError as error:  # not a WhatsApp export, or a broken zip
        clear_work()
        st.error(str(error))
        return
    except Exception:  # the embedding model failed while indexing
        clear_work()
        st.error(MODEL_ERROR)
        return

    # 1. Draw every tab first, with inputs disabled while busy, so nothing clickable is left
    #    over from an earlier run while the model works
    ask, summary, stats = st.tabs(["💬 Ask", "📝 Summary", "📊 Stats"])
    with ask:
        answer_space = ask_tab()
    with summary:
        summary_space = summary_tab()
    with stats:
        stats_tab(chat)

    # 2. Then do the slow model work (at most one job per run)
    if not st.session_state.busy:
        return
    question = st.session_state.pending_question
    summary_requested = st.session_state.summary_requested
    # Take the job off the list BEFORE starting it: after a Stop click this run can't change
    # session_state any more (Streamlit ends the run at every access), so clearing it afterwards
    # would never happen and the next run would start the same job again
    clear_work()
    if question:
        answer_pending_question(chat, question, answer_space)
    elif summary_requested:
        write_summary(chat, summary_space)
    st.rerun()  # redraw with the result and the inputs enabled again


# Streamlit runs this file as "__main__"; tests import the tab functions without running the page
if __name__ == "__main__":
    main()
