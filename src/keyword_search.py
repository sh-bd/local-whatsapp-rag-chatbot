import math
import re
import unicodedata
from collections import Counter

# Common English words that say nothing about what is being searched for
# ("didn", "t" etc. come from splitting words like "didn't")
STOPWORDS = {
    "a", "about", "an", "and", "any", "are", "at", "be", "by", "can", "did", "didn", "do", "does", "doesn",
    "don", "for", "from", "get", "got", "had", "has", "have", "he", "her", "his", "how", "i", "in", "is",
    "isn", "it", "me", "much", "many", "my", "new", "of", "on", "or", "our", "s", "say", "said", "she", "t",
    "tell", "that", "the", "their", "them", "there", "they", "this", "to", "was", "wasn", "we", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "you", "your",
}

# Letters, digits, and the whole Bangla unicode block (U+0980 to U+09FF).
# Python's \w alone misses Bangla vowel signs, which would cut "কথা" into "কথ".
WORD = re.compile(f"[\\w{chr(0x0980)}-{chr(0x09FF)}]+")

# BM25 settings (the usual defaults):
# K1 = how quickly repeating a word stops adding to the score
# B = how much long chunks are penalised (0 = not at all, 1 = fully)
K1 = 1.5
B = 0.75

# The "too common words" filter only makes sense when there are enough chunks to compare
MIN_CHUNKS_FOR_FILTER = 10

CONSONANTS = "bcdfghjklmnpqrstvwxz"


def stem(word):
    # A very simple stemmer so different forms of a word match:
    # papers -> paper, meetings -> meeting -> meet, accepted -> accept, leaving / leave -> leav
    if len(word) >= 4 and word.endswith("s"):
        word = word[:-1]  # plural first, so "meetings" can then lose "ing" too
    if len(word) > 4 and word.endswith("eed"):
        word = word[:-1]  # agreed -> agree (only the "d"); "need" is too short and stays
    else:
        for suffix in ["ing", "ed"]:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]  # leave -> leav, so it matches leaving -> leav
    if len(word) > 3 and word[-1] == word[-2] and word[-1] in CONSONANTS:
        word = word[:-1]  # planned -> plann -> plan (consonants only, so "6400" stays "6400")
    return word


def split_words(text):
    # Typed Bangla often has invisible joiner characters inside words; remove them so words stay whole
    text = text.replace("\N{ZERO WIDTH NON-JOINER}", "").replace("\N{ZERO WIDTH JOINER}", "")
    # Letters like "য়" can be stored in two ways; NFC makes them the same
    return WORD.findall(unicodedata.normalize("NFC", text.lower()))


def tokenize(text):
    # "Salma's papers were accepted!" -> ["salma", "paper", "accept"]
    return [stem(w) for w in split_words(text) if w not in STOPWORDS]


class KeywordIndex:
    # BM25: the classic search-engine ranking. A chunk scores high when it contains
    # the question's words, especially rare words, which say more than common ones.

    def __init__(self, texts):
        self.word_counts = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.word_counts]
        self.average_length = sum(self.lengths) / max(len(texts), 1)

        # In how many chunks each word appears
        self.chunks_with_word = Counter()
        for counts in self.word_counts:
            self.chunks_with_word.update(counts.keys())

    def rarity(self, word):
        # IDF: high for words in few chunks, near 0 for words in almost every chunk
        total = len(self.word_counts)
        having = self.chunks_with_word[word]
        return math.log(1 + (total - having + 0.5) / (having + 0.5))

    def score(self, words, i):
        counts = self.word_counts[i]
        length_factor = 1 - B + B * self.lengths[i] / self.average_length
        total = 0
        for word in words:
            count = counts[word]
            if count:
                total += self.rarity(word) * count * (K1 + 1) / (count + K1 * length_factor)
        return total

    def useful_words(self, question):
        # Words found in most chunks (like the participants' names) match everything,
        # so they can't help pick the right chunk; skip them (only in chats big enough to tell)
        total = len(self.word_counts)
        words = []
        for word in tokenize(question):
            too_common = total >= MIN_CHUNKS_FOR_FILTER and self.chunks_with_word[word] > total / 2
            if not too_common:
                words.append(word)
        return words

    def search(self, question, k):
        # Returns the positions of the k best matching chunks (only chunks with a match), best first
        if self.average_length == 0:
            return []  # no chunk has any searchable words

        words = self.useful_words(question)
        scored = []
        for i in range(len(self.word_counts)):
            points = self.score(words, i)
            if points > 0:
                scored.append((-points, i))  # negative, so sorting puts the highest score first
        scored.sort()  # equal scores: the earlier chunk comes first
        return [i for points, i in scored[:k]]
