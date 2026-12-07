import io
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Message:
    time: datetime
    sender: str
    text: str


# Matches the start of a message line, e.g.
#   Android: "03/11/2026, 18:40 - Tanvir: hello"
#   iPhone:  "[3/11/26, 6:40:12 PM] Tanvir: hello"
LINE_START = re.compile(
    r"^\[?(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4}),?\s+"  # date
    r"(\d{1,2}):(\d{2})(?::\d{2})?\s*([ap]\.?m\.?)?"   # time + optional am/pm
    r"\]?\s*-?\s*(.*)$",                               # rest of the line
    re.IGNORECASE,
)

# Messages that carry no useful text
SKIP_TEXTS = {
    "<media omitted>",
    "image omitted",
    "video omitted",
    "audio omitted",
    "sticker omitted",
    "gif omitted",
    "document omitted",
    "this message was deleted",
    "you deleted this message",
    "null",
}

EDITED_TAG = "<This message was edited>"


def clean_line(line):
    # WhatsApp adds invisible unicode characters; turn them into normal spaces or remove them
    line = line.replace(" ", " ").replace(" ", " ")
    return line.replace("‎", "").replace("‏", "").rstrip()


def is_day_first(raw_dates):
    # Decide between DD/MM and MM/DD by looking for a number above 12
    for first, second in raw_dates:
        if first > 12:
            return True
        if second > 12:
            return False
    return True  # can't tell, so use day-first (the format in most countries)


def to_datetime(first, second, year, hour, minute, am_pm, day_first):
    day, month = (first, second) if day_first else (second, first)
    if year < 100:
        year += 2000
    if am_pm:
        is_pm = am_pm.lower().startswith("p")
        hour = hour % 12 + (12 if is_pm else 0)
    return datetime(year, month, day, hour, minute)


def parse_chat(text):
    # Pass 1: group lines into raw messages (a message can span multiple lines)
    raw = []
    for line in text.splitlines():
        line = clean_line(line)
        match = LINE_START.match(line)
        if match:
            raw.append(list(match.groups()))
        elif raw and line:
            raw[-1][6] += "\n" + line  # continuation of previous message

    # Pass 2: work out the date format, then build Message objects
    day_first = is_day_first([(int(r[0]), int(r[1])) for r in raw])
    messages = []
    for first, second, year, hour, minute, am_pm, rest in raw:
        # System lines ("Rahim created group") have no "sender: " part
        if ": " not in rest:
            continue
        sender, body = rest.split(": ", 1)
        body = body.replace(EDITED_TAG, "").strip()
        if not body or body.lower() in SKIP_TEXTS:
            continue

        time = to_datetime(int(first), int(second), int(year), int(hour), int(minute), am_pm, day_first)
        messages.append(Message(time, sender.strip(), body))
    return messages


def read_export(file_name, data):
    # Accepts the raw bytes of a .txt export or a .zip export (chat + media)
    if file_name.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            txt_name = next(n for n in zf.namelist() if n.lower().endswith(".txt"))
            data = zf.read(txt_name)
    return data.decode("utf-8-sig")  # utf-8-sig removes a hidden BOM if present
