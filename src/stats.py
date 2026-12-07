from collections import Counter


def month_range(start, end):
    # Every month from start to end as "YYYY-MM", including months with no messages
    months = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.append(f"{year}-{month:02d}")
        month += 1
        if month == 13:
            year, month = year + 1, 1
    return months


def message_time(message):
    return message.time


def chat_stats(messages):
    # Simple counts for the Stats tab; plain Python, no LLM needed
    messages = sorted(messages, key=message_time)  # exports are in order, but don't rely on it
    per_day = Counter(m.time.date() for m in messages)
    busiest_day, busiest_count = per_day.most_common(1)[0]

    per_month_counts = Counter(m.time.strftime("%Y-%m") for m in messages)
    per_month = []
    for month in month_range(messages[0].time, messages[-1].time):
        per_month.append((month, per_month_counts[month]))  # Counter gives 0 for missing months

    per_hour_counts = Counter(m.time.hour for m in messages)
    per_hour = [(hour, per_hour_counts[hour]) for hour in range(24)]

    return {
        "total": len(messages),
        "first": messages[0].time,
        "last": messages[-1].time,
        "active_days": len(per_day),
        "busiest_day": busiest_day,
        "busiest_count": busiest_count,
        "per_person": Counter(m.sender for m in messages).most_common(),  # most active first
        "per_month": per_month,
        "per_hour": per_hour,
    }
