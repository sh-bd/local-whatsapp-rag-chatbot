import io
import zipfile
from datetime import datetime
from pathlib import Path

from src.parser import parse_chat, read_export

SAMPLE = Path(__file__).parent.parent / "sample_data" / "sample_chat.txt"


def test_android_format():
    msgs = parse_chat("03/11/2026, 18:40 - Tanvir: hello there")
    assert len(msgs) == 1
    assert msgs[0].sender == "Tanvir"
    assert msgs[0].text == "hello there"
    assert msgs[0].time == datetime(2026, 11, 3, 18, 40)


def test_iphone_format_with_am_pm():
    # iPhone exports use brackets, seconds and a hidden narrow space before PM
    msgs = parse_chat("[3/11/26, 6:40:12 PM] Tanvir: hello")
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


def test_multiline_message_is_joined():
    text = "03/11/2026, 18:40 - Tanvir: line one\nline two\nline three"
    msgs = parse_chat(text)
    assert len(msgs) == 1
    assert msgs[0].text == "line one\nline two\nline three"


def test_system_media_and_deleted_are_skipped():
    text = (
        "01/11/2026, 09:12 - Rahim created group \"Gang\"\n"
        "01/11/2026, 09:13 - Rahim: <Media omitted>\n"
        "01/11/2026, 09:14 - Rahim: This message was deleted\n"
        "01/11/2026, 09:15 - Rahim: real message"
    )
    msgs = parse_chat(text)
    assert [m.text for m in msgs] == ["real message"]


def test_edited_tag_is_removed():
    msgs = parse_chat("06/11/2026, 13:05 - Tanvir: got tickets <This message was edited>")
    assert msgs[0].text == "got tickets"


def test_sample_chat():
    msgs = parse_chat(SAMPLE.read_text())
    assert len(msgs) == 25  # system, media and deleted lines are dropped
    assert {m.sender for m in msgs} == {"Rahim", "Nadia", "Tanvir"}


def test_read_export_from_zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("WhatsApp Chat with Gang.txt", "03/11/2026, 18:40 - A: hi")
        zf.writestr("IMG-001.jpg", b"fake image")
    text = read_export("export.zip", buffer.getvalue())
    assert parse_chat(text)[0].text == "hi"
