import codecs
import io
import os
import re
import zipfile
import zlib
from dataclasses import dataclass
from datetime import date, datetime


@dataclass
class Message:
    time: datetime
    sender: str
    text: str


# Start of a new message, e.g.
#   Android: "03/11/2026, 18:40 - Tanvir: hello"
#   iPhone:  "[3/11/26, 6:40:12 PM] Tanvir: hello"
# "first" and "second" are day and month; which is which is decided later
HEADER = re.compile(
    r"^\[?(?P<first>\d{1,2})[/.-](?P<second>\d{1,2})[/.-](?P<year>\d{2,4}),?\s+"  # date
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::\d{2})?\s*(?P<am_pm>[ap]\.?m\.?)?"     # time
    r"(?:\] | - )(?P<rest>.*)$",                                                    # "] " or " - " then the rest
    re.IGNORECASE,
)

# iPhone puts this hidden mark before text that WhatsApp wrote itself (media, deleted, system notes)
LRM = "\N{LEFT-TO-RIGHT MARK}"

# Other hidden formatting characters WhatsApp adds; they carry no text
HIDDEN_CHARS = [
    "\N{RIGHT-TO-LEFT MARK}",
    "\N{ZERO WIDTH NO-BREAK SPACE}",
    "\N{LEFT-TO-RIGHT EMBEDDING}",
    "\N{RIGHT-TO-LEFT EMBEDDING}",
    "\N{POP DIRECTIONAL FORMATTING}",
    "\N{LEFT-TO-RIGHT OVERRIDE}",
    "\N{RIGHT-TO-LEFT OVERRIDE}",
    "\N{LEFT-TO-RIGHT ISOLATE}",
    "\N{RIGHT-TO-LEFT ISOLATE}",
    "\N{FIRST STRONG ISOLATE}",
    "\N{POP DIRECTIONAL ISOLATE}",
]

# Special spaces (e.g. before "PM" on iPhone) that should be normal spaces
SPECIAL_SPACES = ["\N{NARROW NO-BREAK SPACE}", "\N{NO-BREAK SPACE}"]

# Messages that carry no useful text (compared in lowercase)
SKIP_TEXTS = {"<media omitted>", "this message was deleted", "you deleted this message", "null"}

# Android system lines that contain ": " and could look like a message, e.g. 'Rahim changed the subject to "Trip: Cox"'
SYSTEM_PHRASES = [" created group", " changed the ", " added ", " removed ", " left", " joined ", " pinned "]

# iPhone media sent with a caption ends with one of these tags; we keep the caption
MEDIA_TAGS = ["image omitted", "video omitted", "audio omitted", "sticker omitted", "gif omitted"]

EDITED_TAG = "<This message was edited>"


def clean_line(line):
    for space in SPECIAL_SPACES:
        line = line.replace(space, " ")
    for char in HIDDEN_CHARS:
        line = line.replace(char, "")
    # A leading LRM would stop the line from matching HEADER; LRMs inside the text are kept for clean_body
    return line.lstrip(LRM).rstrip()


def shared_file_name(line):
    # iPhone: "paper.pdf • 6 pages document omitted"   Android: "paper.pdf (file attached)"
    line = line.replace(LRM, "").strip()
    if line.lower().endswith("document omitted"):
        return line[: -len("document omitted")].split(" \N{BULLET} ")[0].strip()
    if line.endswith("(file attached)"):
        return line[: -len("(file attached)")].strip()
    return None


def clean_body(body):
    # Returns the useful text of a message, or "" if there is none
    lines = body.replace(EDITED_TAG, "").strip().split("\n")

    # Shared files become "[shared file: name]"; caption lines are kept
    has_file = False
    for i, line in enumerate(lines):
        name = shared_file_name(line)
        if name:
            lines[i] = f"[shared file: {name}]"
            has_file = True
    if has_file:
        return "\n".join(lines).replace(LRM, "").strip()

    # Text WhatsApp wrote itself: media, deleted messages, system notes
    if body.startswith(LRM):
        return ""

    # Media with a caption: "nice view <LRM>image omitted" -> "nice view"
    last = lines[-1]
    for tag in MEDIA_TAGS:
        if last.lower().endswith(LRM + tag):
            lines[-1] = last[: -len(LRM + tag)]

    text = "\n".join(lines).replace(LRM, "").strip()
    if text.lower().rstrip(".") in SKIP_TEXTS or text.startswith("<attached:"):
        return ""
    return text


def is_real_date(first, second, year):
    # True if the numbers make a real date as DD/MM or as MM/DD (rules out e.g. 31/02 or 13/13)
    for day, month in [(first, second), (second, first)]:
        try:
            date(year, month, day)
            return True
        except ValueError:
            pass
    return False


def is_day_first(entries):
    # Vote: a first number above 12 can only be a day (DD/MM), a second number above 12 means MM/DD
    day_first_votes = sum(1 for e in entries if e["first"] > 12)
    month_first_votes = sum(1 for e in entries if e["second"] > 12)
    return day_first_votes >= month_first_votes  # on a tie (or no clue) use DD/MM, the most common format


def to_datetime(entry, day_first):
    if day_first:
        day, month = entry["first"], entry["second"]
    else:
        day, month = entry["second"], entry["first"]

    hour = entry["hour"]
    if entry["am_pm"]:
        # 12 am -> 0, 1-11 am stay, 12 pm -> 12, 1-11 pm -> 13-23
        hour = hour % 12
        if entry["am_pm"].lower().startswith("p"):
            hour += 12
    return datetime(entry["year"], month, day, hour, entry["minute"])


def read_header(line):
    # Returns the header parts as a dict, or None if the line doesn't start a new message
    match = HEADER.match(line)
    if not match:
        return None

    entry = match.groupdict()
    for key in ["first", "second", "year", "hour", "minute"]:
        entry[key] = int(entry[key])
    if entry["year"] < 100:
        entry["year"] += 2000

    if not is_real_date(entry["first"], entry["second"], entry["year"]):
        return None  # looks like a date but isn't, so it's normal text
    return entry


def parse_chat(text):
    # Pass 1: group lines into entries (a message can span multiple lines)
    entries = []
    for line in text.splitlines():
        line = clean_line(line)
        entry = read_header(line)
        if entry:
            entries.append(entry)
        elif entries and line:
            entries[-1]["rest"] += "\n" + line  # continuation of the previous message

    # Pass 2: work out the date format, then build Message objects
    day_first = is_day_first(entries)
    messages = []
    for entry in entries:
        # System lines ("Rahim created group") have no "sender: " part
        if ": " not in entry["rest"]:
            continue
        sender, body = entry["rest"].split(": ", 1)
        if any(phrase in sender for phrase in SYSTEM_PHRASES):
            continue

        text = clean_body(body)
        if not text:
            continue

        try:
            time = to_datetime(entry, day_first)
        except ValueError:
            continue  # impossible date or hour in the chosen format, e.g. 25:00
        messages.append(Message(time, sender.replace(LRM, "").strip(), text))
    return messages


def pick_chat_file(zf):
    # The chat .txt inside an exported zip (which may also hold photos and other shared files)
    txt_files = []
    for name in zf.namelist():
        if name.lower().endswith(".txt") and not name.startswith("__MACOSX"):  # __MACOSX = Finder junk
            txt_files.append(name)

    if not txt_files:
        raise ValueError("No chat .txt file found in the zip")

    # iPhone names it "_chat.txt", Android "WhatsApp Chat with ....txt"; prefer those over other shared .txt files
    for name in txt_files:
        base = os.path.basename(name)
        if base == "_chat.txt" or base.startswith("WhatsApp Chat"):
            return name
    return txt_files[0]


def find_chat_in_zip(data):
    # Returns the bytes of the chat .txt inside an exported .zip
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            return zf.read(pick_chat_file(zf))
    except (zipfile.BadZipFile, zlib.error):  # not a zip, or damaged inside (bad checksum or compressed data)
        raise ValueError("This zip file can't be opened. Export the chat again and upload the new file.")


def read_export(file_name, data):
    # Accepts the raw bytes of a .txt export or a .zip export (chat + media)
    if file_name.lower().endswith(".zip"):
        data = find_chat_in_zip(data)

    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    return data.decode("utf-8-sig", errors="replace")  # utf-8-sig drops a hidden BOM; odd bytes become "?"
