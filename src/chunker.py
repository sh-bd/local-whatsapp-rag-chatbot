def format_message(msg):
    # Turns a Message into one readable line, e.g. "[2026-11-03 18:40] Tanvir: hello"
    return f"[{msg.time:%Y-%m-%d %H:%M}] {msg.sender}: {msg.text}"


def group_texts(texts, max_chars):
    # Packs texts into blocks of at most max_chars, never splitting a single text
    blocks = []
    current = []
    size = 0

    for text in texts:
        if current and size + len(text) > max_chars:
            blocks.append("\n".join(current))
            current, size = [], 0
        current.append(text)
        size += len(text) + 1  # +1 for the newline

    if current:
        blocks.append("\n".join(current))
    return blocks


def chunk_messages(messages, max_chars):
    lines = [format_message(m) for m in messages]
    return group_texts(lines, max_chars)
