import sys

from src.chunker import chunk_messages, group_texts
from src.llm import ask_llm, exit_if_not_ready, print_stream, stream_llm
from src.parser import parse_chat, read_export

# Chat chunk size: 10k chars is ~2.5k tokens in English, up to ~6k in Bangla (measured); see num_ctx in llm.py
CHUNK_CHARS = 10_000

# Notes are mostly English, so the final step can take more text (~16k chars is ~4k tokens)
NOTES_CHARS = 16_000

# Most merge rounds allowed for very long chats (each round roughly halves the notes)
MAX_MERGE_ROUNDS = 3

SYSTEM = (
    "You summarize WhatsApp conversations. Only use facts from the given text. Never invent details. "
    "Messages may be in English, Bangla, or Banglish (Bangla written in English letters). "
    "Always write your answer in English."
)

# Map step: short notes for one part of the chat
NOTES_PROMPT = """Write concise bullet-point notes about this part of a WhatsApp chat, grouped by date.
Keep names, dates, decisions, outcomes (e.g. accepted, rejected, done), plans, numbers and money amounts.
Refer to people by their names.

{text}"""

# Reduce step: combine notes when there are too many
MERGE_PROMPT = """Merge these notes from consecutive parts of a WhatsApp chat into one set of concise bullet points.
Keep names, dates, decisions, plans, numbers and money amounts. Remove duplicates.

{text}"""

FINAL_PROMPT = """{info}

Using the content below, write a summary of the chat with these sections:
## Overview
(2-3 sentences: what the chat is about)
## Key Topics
## Timeline
(month by month; under each month list the specific events, decisions, outcomes and numbers - keep the details)
## Decisions & Plans
## Who Said What
(one line per person describing their role in your own words, no direct quotes)

Content:
{text}"""


def chat_info(messages):
    # Basic facts the model can't easily count by itself
    people = sorted({m.sender for m in messages})
    start, end = messages[0].time, messages[-1].time
    return f"Participants: {', '.join(people)}\nPeriod: {start:%d %b %Y} to {end:%d %b %Y}\nMessages: {len(messages)}"


def total_chars(texts):
    return sum(len(t) for t in texts)


def map_reduce(chunks, on_progress=None):
    # Map: take notes on each chunk separately
    notes = []
    for i, chunk in enumerate(chunks, start=1):
        # A single huge message can make a chunk too big; cut it so the prompt never overflows
        notes.append(ask_llm(NOTES_PROMPT.format(text=chunk[:CHUNK_CHARS]), SYSTEM))
        if on_progress:
            on_progress(i, len(chunks))

    # Reduce: merge notes until they fit in one prompt (only needed for very long chats)
    # Limited rounds so it can never loop for hours
    for _ in range(MAX_MERGE_ROUNDS):
        if len(notes) == 1 or total_chars(notes) <= NOTES_CHARS:
            break
        groups = group_texts(notes, NOTES_CHARS)
        notes = [ask_llm(MERGE_PROMPT.format(text=g), SYSTEM) for g in groups]

    return "\n\n".join(notes)


def stream_summary(messages, on_progress=None):
    # Takes the notes now (map-reduce), then returns the final summary as pieces while it is written.
    # Only the final step streams: it is the only text the user reads.
    if not messages:
        return iter(["No messages found to summarize."])

    chunks = chunk_messages(messages, CHUNK_CHARS)
    if len(chunks) == 1:
        text = chunks[0]  # short chat: fits in one prompt as-is
    else:
        text = map_reduce(chunks, on_progress)

    # If notes are still too long, cut them ourselves; otherwise Ollama silently drops the start of the prompt
    text = text[:NOTES_CHARS]
    return stream_llm(FINAL_PROMPT.format(info=chat_info(messages), text=text), SYSTEM)


def summarize_chat(messages, on_progress=None):
    # The whole summary at once
    return "".join(stream_summary(messages, on_progress)).strip()


def show_progress(done, total):
    print(f"  chunk {done}/{total} done", flush=True)


def main(path):
    exit_if_not_ready()
    with open(path, "rb") as f:
        msgs = parse_chat(read_export(path, f.read()))
    if not msgs:
        sys.exit("No messages found. Is this a WhatsApp chat export?")

    print(f"Parsed {len(msgs)} messages. Summarizing...\n", flush=True)
    print_stream(stream_summary(msgs, on_progress=show_progress))


# Run from the terminal: python -m src.summarizer path/to/chat.zip (or .txt)
if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.summarizer path/to/chat.zip")
    try:
        main(sys.argv[1])
    except KeyboardInterrupt:
        print("\nBye!")  # Ctrl-C exits cleanly
