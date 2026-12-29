import json
import sys
import time

from src.llm import exit_if_not_ready
from src.qa import answer_question, find_relevant_chunks, join_excerpts, load_chat

# Phrases that mean the bot said it couldn't find the answer
NOT_FOUND_PHRASES = ["couldn't find", "could not find", "not mention", "no information", "not found"]


def load_cases(path):
    # Each case: {"question": ..., "evidence": text that holds the answer (or null if the chat
    # can't answer it), "answer": words the answer must contain}
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    for n, case in enumerate(cases, start=1):
        if "question" not in case or "evidence" not in case or "answer" not in case:
            sys.exit(f"Case {n} needs 'question', 'evidence' and 'answer'")
        if not isinstance(case["answer"], list):
            sys.exit(f"Case {n}: 'answer' must be a list of words, e.g. [\"6400\"]")
        if case["evidence"] == "":
            sys.exit(f"Case {n}: empty evidence would always be found; use null for 'not in chat'")
        if case["evidence"] is not None and not case["answer"]:
            sys.exit(f"Case {n} has evidence but no expected answer words, so it would always pass")
    return cases


def check_retrieval(chat, case):
    # Did search bring back the message that holds the answer?
    hits = find_relevant_chunks(chat, case["question"])
    excerpts = join_excerpts(hits, chat.messages).lower()
    return case["evidence"].lower() in excerpts


def check_answer(chat, case):
    # Does the final answer contain the expected words (or say "not found" when it should)?
    answer, _ = answer_question(chat, case["question"])
    text = answer.lower().replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")  # couldn’t -> couldn't
    if case["evidence"] is None:
        passed = any(phrase in text for phrase in NOT_FOUND_PHRASES)
    else:
        passed = all(word.lower() in text for word in case["answer"])
    return passed, answer


def label(passed):
    if passed:
        return "PASS"
    return "FAIL"


def main(chat_path, questions_path, with_answers):
    exit_if_not_ready()
    with open(chat_path, "rb") as f:
        chat = load_chat(chat_path, f.read())
    cases = load_cases(questions_path)

    answerable = 0
    retrieval_passed = 0
    answers_passed = 0
    for case in cases:
        # Search check only for questions the chat can answer (there is nothing to find otherwise)
        if case["evidence"] is None:
            line = f"[ -- ] search  {case['question']}  (not in chat)"
        else:
            answerable += 1
            found = check_retrieval(chat, case)
            if found:
                retrieval_passed += 1
            line = f"[{label(found)}] search  {case['question']}"

        if with_answers:
            start = time.time()
            correct, answer = check_answer(chat, case)
            if correct:
                answers_passed += 1
            seconds = time.time() - start
            line += f"\n[{label(correct)}] answer  ({seconds:.0f}s) {answer[:150]}"
        print(line, flush=True)

    print(f"\nSearch:  {retrieval_passed}/{answerable} answerable questions found the right messages")
    if with_answers:
        print(f"Answers: {answers_passed}/{len(cases)} correct (including 'not in chat' questions)")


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
