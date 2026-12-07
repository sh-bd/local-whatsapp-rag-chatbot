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


def search_chunks(messages, max_chars, overlap):
    # Small chunks for search. Each chunk repeats the last `overlap` messages of the previous one,
    # so a question and its reply are less likely to end up in different chunks.
    if overlap < 0:
        raise ValueError("overlap can't be negative")

    lines = [format_message(m) for m in messages]
    chunks = []
    start = 0
    first_new = 0  # first message not in any chunk yet
    while start < len(lines):
        # Take messages until the chunk is full, but always at least one new message
        # (otherwise a chunk could be just a copy of the previous chunk's overlap)
        end = start
        size = 0
        while end < len(lines):
            line_size = len(lines[end]) + 1
            if end > first_new and size + line_size > max_chars:
                break
            size += line_size
            end += 1

        chunks.append({
            "text": "\n".join(lines[start:end]),
            "start": messages[start].time,
            "end": messages[end - 1].time,
            "first": start,  # position of the chunk's first and last message in the chat
            "last": end - 1,
        })
        if end == len(lines):
            break

        # Step back for the overlap, but at most a third of the chunk, so we always move forward
        # and long messages aren't stored many times
        step_back = min(overlap, (end - start) // 3)
        first_new = end
        start = end - step_back
    return chunks
