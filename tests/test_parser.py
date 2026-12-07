import io
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from src.parser import parse_chat, read_export

SAMPLE = Path(__file__).parent.parent / "sample_data" / "sample_chat.txt"

LRM = "\N{LEFT-TO-RIGHT MARK}"


def make_zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buffer.getvalue()


# --- formats ---

def test_android_format():
    msgs = parse_chat("03/11/2026, 18:40 - Tanvir: hello there")
    assert len(msgs) == 1
    assert msgs[0].sender == "Tanvir"
    assert msgs[0].text == "hello there"
    assert msgs[0].time == datetime(2026, 11, 3, 18, 40)


def test_iphone_format_with_am_pm():
    # iPhone exports use brackets, seconds and a narrow space before PM
    msgs = parse_chat("[3/11/26, 6:40:12\N{NARROW NO-BREAK SPACE}PM] Tanvir: hello")
    assert msgs[0].time == datetime(2026, 11, 3, 18, 40)
    assert msgs[0].sender == "Tanvir"


def test_12_am_and_12_pm():
    msgs = parse_chat("01/01/2026, 12:05 am - A: midnight\n01/01/2026, 12:05 pm - A: noon")
    assert msgs[0].time.hour == 0
    assert msgs[1].time.hour == 12


def test_month_first_is_detected():
    # 25 can't be a month, so this chat must be MM/DD
    text = "01/02/2026, 10:00 - A: hi\n12/25/2026, 10:00 - B: merry christmas"
    msgs = parse_chat(text)
    assert msgs[0].time == datetime(2026, 1, 2, 10, 0)
    assert msgs[1].time == datetime(2026, 12, 25, 10, 0)


def test_hidden_characters_are_removed():
    text = "\N{ZERO WIDTH NO-BREAK SPACE}\N{LEFT-TO-RIGHT EMBEDDING}03/11/2026, 18:40 - A: hi\N{POP DIRECTIONAL FORMATTING}"
    msgs = parse_chat(text)
    assert msgs[0].text == "hi"


# --- multi-line messages ---

def test_multiline_message_is_joined():
    text = "03/11/2026, 18:40 - Tanvir: line one\nline two\nline three"
    msgs = parse_chat(text)
    assert len(msgs) == 1
    assert msgs[0].text == "line one\nline two\nline three"


def test_date_inside_a_message_is_not_a_new_message():
    # No " - " after the time, so it's just text in the previous message
    text = "03/11/2026, 18:40 - A: schedule:\n04/11/2026, 10:00 meeting with sir"
    msgs = parse_chat(text)
    assert len(msgs) == 1
    assert msgs[0].text == "schedule:\n04/11/2026, 10:00 meeting with sir"


def test_impossible_date_does_not_crash():
    text = "03/11/2026, 18:40 - A: old note\n31/02/2026, 10:00 - B: hi"
    msgs = parse_chat(text)
    assert len(msgs) == 1
    assert "31/02/2026" in msgs[0].text


def test_one_odd_date_does_not_flip_the_whole_chat():
    # Two DD/MM clues vs one MM/DD clue -> DD/MM wins
    text = (
        "13/11/2026, 10:00 - A: one\n"
        "14/11/2026, 10:00 - A: two\n"
        "12/25/2026, 10:00 - A: odd"
    )
    msgs = parse_chat(text)
    assert msgs[0].time == datetime(2026, 11, 13, 10, 0)


# --- skipped messages ---

def test_system_media_and_deleted_are_skipped():
    text = (
        "01/11/2026, 09:12 - Rahim created group \"Gang\"\n"
        "01/11/2026, 09:13 - Rahim: <Media omitted>\n"
        "01/11/2026, 09:14 - Rahim: This message was deleted\n"
        "01/11/2026, 09:15 - Rahim: real message"
    )
    msgs = parse_chat(text)
    assert [m.text for m in msgs] == ["real message"]


def test_android_system_line_with_colon_is_skipped():
    text = '01/11/2026, 09:12 - Rahim changed the subject to "Trip: Cox"\n01/11/2026, 09:13 - Rahim: hi'
    msgs = parse_chat(text)
    assert [m.sender for m in msgs] == ["Rahim"]
    assert msgs[0].text == "hi"


def test_iphone_whatsapp_notes_are_skipped():
    # iPhone marks text WhatsApp wrote itself with a hidden LRM
    text = (
        f"{LRM}[30/8/26, 13:19:07] Shamim: {LRM}audio omitted\n"
        f"[31/8/26, 02:52:33] Nasim: {LRM}This message was deleted.\n"
        f"[14/8/26, 17:50:08] Shamim: {LRM}Nasim created the username @nasim.\n"
        f"[14/8/26, 17:51:00] Gang: {LRM}Messages and calls are end-to-end encrypted.\n"
        f"[14/8/26, 17:52:00] Shamim: {LRM}GIF omitted\n"
        f"[14/8/26, 17:53:00] Shamim: {LRM}Contact card omitted\n"
        f"[14/8/26, 17:54:00] Shamim: {LRM}<attached: 00000012-PHOTO-2026.jpg>\n"
        f"[14/8/26, 17:55:00] Shamim: real message"
    )
    msgs = parse_chat(text)
    assert [m.text for m in msgs] == ["real message"]
    assert {m.sender for m in msgs} == {"Shamim"}


def test_media_caption_is_kept():
    msgs = parse_chat(f"{LRM}[30/8/26, 13:31:42] Nasim: check this table {LRM}image omitted")
    assert msgs[0].text == "check this table"


def test_typed_text_ending_like_a_tag_is_not_cut():
    # No hidden LRM before "image omitted", so a person typed it
    msgs = parse_chat("[30/8/26, 13:31:42] Nasim: why is it showing image omitted")
    assert msgs[0].text == "why is it showing image omitted"


def test_edited_tag_is_removed():
    msgs = parse_chat("06/11/2026, 13:05 - Tanvir: got tickets <This message was edited>")
    assert msgs[0].text == "got tickets"


# --- shared files ---

def test_shared_document_keeps_file_name():
    text = (
        f"[4/9/26, 11:59:15] Shamim: {LRM}Notes.docx {LRM}document omitted\n"
        f"[4/9/26, 11:59:16] Shamim: {LRM}Paper.pdf \N{BULLET} {LRM}20 pages {LRM}document omitted\n"
        "04/09/2026, 12:00 - Shamim: Report.pdf (file attached)"
    )
    msgs = parse_chat(text)
    assert [m.text for m in msgs] == [
        "[shared file: Notes.docx]",
        "[shared file: Paper.pdf]",
        "[shared file: Report.pdf]",
    ]


def test_caption_above_document_is_kept_separately():
    text = f"[4/9/26, 11:59:15] Shamim: see this\n{LRM}File.pdf \N{BULLET} {LRM}20 pages {LRM}document omitted"
    msgs = parse_chat(text)
    assert msgs[0].text == "see this\n[shared file: File.pdf]"


# --- whole files ---

def test_empty_chat_gives_no_messages():
    assert parse_chat("") == []
    assert parse_chat("not a whatsapp export") == []


def test_sample_chat():
    msgs = parse_chat(SAMPLE.read_text())
    assert len(msgs) == 25  # system, media and deleted lines are dropped
    assert {m.sender for m in msgs} == {"Rahim", "Nadia", "Tanvir"}


def test_read_export_from_zip():
    data = make_zip({"WhatsApp Chat with Gang.txt": "03/11/2026, 18:40 - A: hi", "IMG-001.jpg": b"fake image"})
    assert parse_chat(read_export("export.zip", data))[0].text == "hi"


def test_zip_prefers_chat_file_and_ignores_finder_junk():
    data = make_zip({
        "notes.txt": "03/11/2026, 18:40 - A: wrong file",
        "__MACOSX/._chat.txt": b"\x00\x05\x16\x07\xff",
        "_chat.txt": "[3/11/26, 18:40:00] A: right file",
    })
    assert parse_chat(read_export("export.zip", data))[0].text == "right file"


def test_zip_without_txt_gives_clear_error():
    data = make_zip({"IMG-001.jpg": b"fake image"})
    with pytest.raises(ValueError, match="No chat .txt"):
        read_export("export.zip", data)


def test_utf16_and_bad_bytes_are_read():
    utf16 = "03/11/2026, 18:40 - A: hi".encode("utf-16")
    assert parse_chat(read_export("chat.txt", utf16))[0].text == "hi"

    broken = b"03/11/2026, 18:40 - A: caf\xe9"
    assert parse_chat(read_export("chat.txt", broken))[0].text.startswith("caf")


def test_corrupt_zip_gives_clear_error():
    with pytest.raises(ValueError, match="can't be opened"):
        read_export("chat.zip", b"this is not a zip")


def test_damaged_zip_gives_clear_error():
    # A real zip whose content is broken (bad checksum)
    data = bytearray(make_zip({"_chat.txt": "[3/11/26, 18:40:00] A: " + "hello " * 50}))
    position = data.find(b"hello")
    data[position] ^= 0xFF  # flip one byte inside the stored text
    with pytest.raises(ValueError, match="can't be opened"):
        read_export("chat.zip", bytes(data))


def test_damaged_compressed_zip_gives_clear_error():
    # Broken compressed data fails inside zlib, not with a checksum error
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("_chat.txt", "[3/11/26, 18:40:00] A: " + "hello " * 50)
    data = bytearray(buffer.getvalue())
    start = 30 + len("_chat.txt")  # compressed data starts after the 30-byte header and the file name
    data[start] = 0xFF  # invalid block type for zlib
    with pytest.raises(ValueError, match="can't be opened"):
        read_export("chat.zip", bytes(data))
