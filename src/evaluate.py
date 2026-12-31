import json
import math
import re
import sys
import time

from src.llm import exit_if_not_ready
from src.qa import TOP_K, answer_question, combine_rankings, load_chat, search_all_ways

# Ways to say the chat has no answer: "couldn't find", "does not mention", "no information", "never mentions"...
NOT_FOUND = re.compile(
    r"(n't|not|no|never|nothing|unable to) (\w+ ){0,3}?"
    r"(find|found|mention|say|state|specif|contain|provide|information|answer|know|have|include|see|record)"
    r"|পাইনি|উল্লেখ নেই|তথ্য নেই"
)

# Turns ১৭ into 17: the model sometimes copies Bangla digits
BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

# "hybrid" is what the app uses: meaning + keywords + date; "no date" shows what the date search adds
METHODS = ["meaning", "keywords", "no date", "hybrid"]

# A citation like "(Tanvir, 2026-11-03)" or "[Tanvir, 3 Nov]": brackets with a name, a comma and a date
MONTH = (
    r"(jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?"
    r"|sept?(ember)?|oct(ober)?|nov(ember)?|dec(ember)?)\b"
)
DATE = rf"(\d{{4}}-\d|\d{{1,2}}/\d|\d{{1,2}} {MONTH}|{MONTH} \d)"
CITATION = re.compile(rf"[(\[][^()\[\],]*, {DATE}[^()\[\]]*[)\]]")


def load_cases(path):
    # Each case: {"type": kind of question (optional), "question": ..., "evidence": text that holds
    # the answer (or null if the chat can't answer it), "answer": words the answer must contain}
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    for n, case in enumerate(cases, start=1):
        if "question" not in case or "evidence" not in case or "answer" not in case:
            sys.exit(f"Case {n} needs 'question', 'evidence' and 'answer'")
        if not isinstance(case["answer"], list):
            sys.exit(f"Case {n}: 'answer' must be a list of words, e.g. [\"2500\"]")
        for expected in case["answer"]:
            if not isinstance(expected, str) or not all(word.strip() for word in expected.split("|")):
                sys.exit(f"Case {n}: every 'answer' word must be non-empty text in quotes, e.g. \"2500\"")
        if case["evidence"] is not None and not isinstance(case["evidence"], str):
            sys.exit(f"Case {n}: 'evidence' must be text from the chat, or null")
        if case["evidence"] == "":
            sys.exit(f"Case {n}: empty evidence would always be found; use null for 'not in chat'")
        if case["evidence"] is not None and not case["answer"]:
            sys.exit(f"Case {n} has evidence but no expected answer words, so it would always pass")
    return cases


def evidence_positions(messages, evidence):
    # Positions of the messages that contain the evidence text
    return [i for i, m in enumerate(messages) if evidence.lower() in m.text.lower()]


def holds_evidence(chunk, positions):
    return any(chunk["first"] <= i <= chunk["last"] for i in positions)


def rank_of_evidence(chat, ranking, positions):
    # Place (1 = best) of the first chunk that holds the evidence, or None if it isn't in the top results
    for rank, chunk_number in enumerate(ranking[:TOP_K], start=1):
        if holds_evidence(chat.chunks[chunk_number], positions):
            return rank
    return None


def random_hit_chance(chat, case):
    # Chance that TOP_K chunks picked at random include the evidence: the score to beat
    positions = evidence_positions(chat.messages, case["evidence"])
    total = len(chat.chunks)
    without = sum(1 for chunk in chat.chunks if not holds_evidence(chunk, positions))
    picked = min(TOP_K, total)
    return 1 - math.comb(without, picked) / math.comb(total, picked)


def check_retrieval(chat, case):
    # Returns {method: rank of the evidence}, searching once for all methods
    found = search_all_ways(chat, case["question"])
    rankings = {
        "meaning": found["meaning"],
        "keywords": found["keywords"],
        "no date": combine_rankings([found["meaning"], found["keywords"]]),
        "hybrid": combine_rankings(found.values()),
    }
    positions = evidence_positions(chat.messages, case["evidence"])
    return {method: rank_of_evidence(chat, rankings[method], positions) for method in METHODS}


def has_word(text, word):
    # Whole words and whole numbers only: "2500" is not in "12500", but "15" is in "15th"
    if word[0].isdigit():
        before = r"(?<!\d)(?<!\d\.)"
    else:
        before = r"(?<!\w)"
    if word[-1].isdigit():
        after = r"(?!\d)(?!\.\d*[1-9])"  # 2500.00 is still 2500, 2500.50 isn't
    else:
        after = r"(?!\w)"
    return re.search(before + re.escape(word) + after, text) is not None


def clean_answer(answer):
    text = answer.lower().replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")  # couldn’t -> couldn't
    text = text.translate(BANGLA_DIGITS)
    text = CITATION.sub("", text)  # a cited sender or date must not count as the answer
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 12,500 -> 12500


def says_not_found(text):
    # The refusal must be in the first sentence; "It is Paris. The chat doesn't mention it" is a guess
    text = re.sub(r"^((i'm )?sorry|no)[,.!]\s*", "", text.strip())  # skip a leading "Sorry," or "No."
    first_sentence = re.split(r"[.!?।]\s", text)[0]
    return NOT_FOUND.search(first_sentence) is not None


def is_correct(answer, case):
    # Does the answer contain every expected word (or say "not found" when it should)?
    text = clean_answer(answer)
    if case["evidence"] is None:
        return says_not_found(text)
    for expected in case["answer"]:
        # "roof|rooftop" means either word is fine
        if not any(has_word(text, word) for word in expected.lower().split("|")):
            return False
    return True


def hit_rate(ranks):
    # Hit@5: share of questions whose evidence is in the top 5 chunks
    return sum(1 for rank in ranks if rank) / len(ranks)


def mean_reciprocal_rank(ranks):
    # MRR@5: 1 for rank 1, 1/2 for rank 2, ... 0 when not in the top 5; then the average
    return sum(1 / rank for rank in ranks if rank) / len(ranks)


def group_by_type(results):
    # [(question type, result)] -> {type: [results]}, plus a last group with everything
    groups = {}
    for kind, result in results:
        groups.setdefault(kind, []).append(result)
    groups["ALL"] = [result for kind, result in results]
    return groups


def print_search_table(results):
    # results: a list of (question type, {method: rank})
    print(f"\nSearch (Hit@{TOP_K} / MRR@{TOP_K})")
    print(f"{'type':<12}{'n':>4}" + "".join(f"{method:>16}" for method in METHODS))
    for kind, rows in group_by_type(results).items():
        line = f"{kind:<12}{len(rows):>4}"
        for method in METHODS:
            ranks = [row[method] for row in rows]
            line += f"{hit_rate(ranks):>9.0%} / {mean_reciprocal_rank(ranks):.2f}"
        print(line)


def print_answer_table(results):
    # results: a list of (question type, passed)
    print("\nAnswers (correct / asked)")
    for kind, passed in group_by_type(results).items():
        print(f"{kind:<12}{sum(passed):>4}/{len(passed)}")


def main(chat_path, questions_path, with_answers):
    exit_if_not_ready()
    with open(chat_path, "rb") as f:
        chat = load_chat(chat_path, f.read())
    cases = load_cases(questions_path)
    for case in cases:
        if case["evidence"] and not evidence_positions(chat.messages, case["evidence"]):
            sys.exit(f"Evidence not found in this chat: {case['evidence']}")
    print(f"{len(chat.messages)} messages, {len(chat.chunks)} chunks, {len(cases)} questions\n")

    search_results = []
    random_chances = []
    answer_results = []
    for case in cases:
        kind = case.get("type", "other")
        print(f"{case['question']}  [{kind}]")

        # Search check only for questions the chat can answer (there is nothing to find otherwise)
        if case["evidence"]:
            ranks = check_retrieval(chat, case)
            search_results.append((kind, ranks))
            random_chances.append(random_hit_chance(chat, case))
            print("  rank: " + ", ".join(f"{method} {ranks[method] or '-'}" for method in METHODS), flush=True)

        if with_answers:
            start = time.time()
            answer, _ = answer_question(chat, case["question"])
            passed = is_correct(answer, case)
            answer_results.append((kind, passed))
            label = "PASS" if passed else "FAIL"
            print(f"  [{label}] ({time.time() - start:.0f}s) {answer}", flush=True)

    if search_results:
        print_search_table(search_results)
        print(f"Picking {TOP_K} chunks at random: Hit@{TOP_K} {sum(random_chances) / len(random_chances):.0%}")
    if answer_results:
        print_answer_table(answer_results)


# Run from the terminal:
#   python -m src.evaluate chat.zip questions.json            (search only, fast)
#   python -m src.evaluate chat.zip questions.json --answers  (also checks the model's answers, slow)
if __name__ == "__main__":
    args = sys.argv[1:]
    with_answers = "--answers" in args
    if with_answers:
        args.remove("--answers")
    if len(args) != 2:
        sys.exit("Usage: python -m src.evaluate path/to/chat.zip path/to/questions.json [--answers]")
    main(args[0], args[1], with_answers)
