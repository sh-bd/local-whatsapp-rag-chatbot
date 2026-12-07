from datetime import datetime

from src.parser import Message
from src.stats import chat_stats, month_range


def msg(year, month, day, hour, sender):
    return Message(datetime(year, month, day, hour, 0), sender, "hi")


def test_month_range_fills_gaps_and_crosses_years():
    months = month_range(datetime(2025, 11, 27), datetime(2026, 2, 1))
    assert months == ["2025-11", "2025-12", "2026-01", "2026-02"]


def test_chat_stats():
    msgs = [
        msg(2025, 11, 27, 18, "Shamim"),
        msg(2025, 11, 27, 21, "Nasim"),
        msg(2025, 11, 27, 21, "Nasim"),
        msg(2026, 1, 5, 9, "Nasim"),
    ]
    stats = chat_stats(msgs)
    assert stats["total"] == 4
    assert stats["per_person"] == [("Nasim", 3), ("Shamim", 1)]  # most active first
    assert stats["per_month"] == [("2025-11", 3), ("2025-12", 0), ("2026-01", 1)]  # empty month kept
    assert stats["active_days"] == 2
    assert stats["busiest_count"] == 3
    assert len(stats["per_hour"]) == 24
    assert stats["per_hour"][21] == (21, 2)


def test_single_message_chat():
    stats = chat_stats([msg(2026, 3, 1, 0, "A")])
    assert stats["per_month"] == [("2026-03", 1)]
    assert stats["busiest_count"] == 1


def test_messages_out_of_order():
    stats = chat_stats([msg(2026, 3, 1, 10, "A"), msg(2026, 1, 1, 10, "B")])
    assert stats["first"] < stats["last"]
    assert [m for m, n in stats["per_month"]] == ["2026-01", "2026-02", "2026-03"]
