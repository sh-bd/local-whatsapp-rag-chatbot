from src.keyword_search import split_words

# Month names people type ("mar" is left out: in Banglish it usually means "beating")
MONTHS = [
    ["january", "jan", "januari", "জানুয়ারি", "জানুয়ারী"],
    ["february", "feb", "februari", "ফেব্রুয়ারি", "ফেব্রুয়ারী"],
    ["march", "মার্চ"],
    ["april", "apr", "এপ্রিল"],
    ["may", "মে", "মের"],
    ["june", "jun", "জুন", "জুনে", "জুনের"],
    ["july", "jul", "julai", "জুলাই"],
    ["august", "aug", "agost", "আগস্ট", "আগষ্ট", "অগাস্ট", "অগাষ্ট"],
    ["september", "sept", "sep", "septembor", "সেপ্টেম্বর"],
    ["october", "oct", "octobor", "অক্টোবর"],
    ["november", "nov", "novembor", "নভেম্বর"],
    ["december", "dec", "decembor", "ডিসেম্বর"],
]

# Bangla grammar endings on a month: "octobere", "অক্টোবরের", "ফেব্রুয়ারিতে", "জুলাইয়ে"
BANGLISH_ENDINGS = ["", "e", "er"]
BANGLA_ENDINGS = ["", "ে", "ের", "র", "তে", "য়ে", "য়ের"]

# What can follow the day number: 21st, 9th, ৯ই, ২১শে
DAY_ENDINGS = ["", "st", "nd", "rd", "th", "ই", "শে", "লা", "রা", "ঠা"]

# Words that can stand between the day and the month: "3rd of October", "October er 9 tarikh"
LINK_WORDS = {"of", "er", "r", "maser", "মাসের", "tarikh", "তারিখ", "ই", "শে"}


def month_endings(name):
    if len(name) <= 3:
        return [""]  # "may" + "er" would be "mayer" (mother's), "মে" + "য়ে" would be "মেয়ে" (girl)
    if name.isascii():
        return BANGLISH_ENDINGS
    return BANGLA_ENDINGS


def make_month_numbers():
    # {"october": 10, "octobere": 10, "অক্টোবরের": 10, ...}
    numbers = {}
    for number, names in enumerate(MONTHS, start=1):
        for name in names:
            for ending in month_endings(name):
                word = split_words(name + ending)[0]  # stored the same way as the question's words
                numbers[word] = number
    return numbers


MONTH_NUMBERS = make_month_numbers()


def read_day(word):
    # "21st" -> 21, "৯ই" -> 9, other words -> None
    digits = ""
    for char in word:
        if not char.isdecimal():
            break
        digits += char
    # int() also reads Bangla digits
    if digits and word[len(digits):] in DAY_ENDINGS and 1 <= int(digits) <= 31:
        return int(digits)
    return None


def find_date(question):
    # Returns (month, day) of the first date in the question, or None. A year is ignored
    words = [word for word in split_words(question) if word not in LINK_WORDS]
    for i, word in enumerate(words):
        if word in MONTH_NUMBERS:
            # The day stands right before the month or right after it
            for neighbour in words[max(i - 1, 0) : i] + words[i + 1 : i + 2]:
                day = read_day(neighbour)
                if day:
                    return MONTH_NUMBERS[word], day
    return None


def chunks_on_date(messages, chunks, date):
    # Positions of the chunks with at least one message sent on that month and day
    found = []
    for position, chunk in enumerate(chunks):
        for m in messages[chunk["first"] : chunk["last"] + 1]:
            if (m.time.month, m.time.day) == date:
                found.append(position)
                break
    return found
