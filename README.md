# Local WhatsApp RAG Chatbot

Summarize and ask questions about your exported WhatsApp chats, **100% offline**.
Everything runs on your own machine with local models, so private conversations never leave it.

Built for real chats: iPhone and Android exports, multi-line messages, shared files, and
**code-mixed English / Bangla / Banglish** (Bangla written in English letters).

## Features

- **Chat summary**: overview, key topics, a month-by-month timeline, decisions and who said what (map-reduce over long chats).
- **Question answering (RAG)**: ask anything about the chat and get a short answer with citations like `(Tanvir, 2026-11-03)`.
- **Hybrid search**: meaning (embeddings) + keywords (BM25), combined with Reciprocal Rank Fusion.
- **Says "I couldn't find it"** instead of guessing; clearly off-topic questions skip the model entirely.
- **Evaluation script**: scores search and answers against a question set, so every change is measured.
- **Robust parser**: `.zip` or `.txt` exports, DD/MM and MM/DD dates, 12h/24h times, hidden Unicode marks, system messages, media placeholders, deleted messages.

## How it works

```
WhatsApp export (.zip / .txt)
        |
   parser.py ............ messages: (time, sender, text)
        |
   chunker.py ........... small overlapping chunks (for search) / large chunks (for summaries)
        |
        +--> store.py ........... nomic-embed-text vectors in ChromaDB   (search by meaning)
        +--> keyword_search.py .. BM25 index                             (search by keywords)
                    |
              qa.py: Reciprocal Rank Fusion -> top 5 chunks -> qwen3:8b -> answer + sources

   summarizer.py: notes per chunk (map) -> merge notes (reduce) -> final structured summary
```

## Tech stack

| Part | Choice | Why |
|---|---|---|
| LLM | `qwen3:8b` via [Ollama](https://ollama.com) | Handled Banglish clearly better than `llama3.1:8b` in testing |
| Embeddings | `nomic-embed-text` via Ollama | Small and fast, runs locally |
| Vector DB | ChromaDB (on disk) | No server needed; index is reused between runs |
| Keyword search | Hand-written BM25 | ~100 lines, no extra dependency |
| Tests | pytest (89 tests) | The LLM is faked in tests, so they run in under a second |

No LangChain on purpose: the RAG pipeline is plain Python, so every step is visible and explainable.

## Setup

Requires Python 3.11+ and [Ollama](https://ollama.com/download).

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text

git clone https://github.com/sh-bd/local-whatsapp-rag-chatbot.git
cd local-whatsapp-rag-chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Export a chat:** WhatsApp → open the chat → ⋮ / contact name → *Export chat* → *Without media*.
Put the `.zip` in a `data/` folder (git-ignored, so real chats are never committed).

## Usage

```bash
# Ask questions (type an empty line or press Ctrl-D to quit)
python -m src.qa data/your_chat.zip

# Summarize the whole chat (a few minutes for long chats)
python -m src.summarizer data/your_chat.zip

# Try it on the included fake chat
python -m src.qa sample_data/sample_chat.txt
```

Example:

```
You: How much is the guesthouse per night?

Bot: 2500 taka per night (Tanvir, 2026-11-03).

  source: 01 Nov 2026 09:15 - 06 Nov 2026 13:07 (found by meaning + keywords)
  source: 05 Nov 2026 21:16 - 20 Nov 2026 22:35 (found by meaning)
```

Use a different model with `CHAT_MODEL=llama3.1:8b python -m src.qa ...`.

## Evaluation

A question file lists, for each question, the text that holds the answer (`evidence`) and words the answer must contain:

```json
{"question": "How much is the guesthouse per night?", "evidence": "Guesthouse is 2500 per night", "answer": ["2500"]}
```

```bash
python -m src.evaluate sample_data/sample_chat.txt sample_data/sample_eval.json            # search only, seconds
python -m src.evaluate sample_data/sample_chat.txt sample_data/sample_eval.json --answers  # also checks answers
```

Results on a real 420-message code-mixed (English/Banglish/Bangla) chat, 13 questions:

| | Search found the right messages | Correct answers |
|---|---|---|
| Embeddings only | 6/10 | not measured |
| **Hybrid (embeddings + BM25)** | **9/10** | **10/13** |

The sample chat is small (2 chunks), so it checks the pipeline works but can't show ranking differences.

## Design decisions

- **Hybrid search.** `nomic-embed-text` is trained mostly on English, so Banglish messages often rank low by meaning. BM25 finds exact rare words ("presentation", "Overleaf") and fixed most misses. Words that appear in most chunks (like the participants' names) are ignored, and a small stemmer matches "papers" with "paper".
- **Reciprocal Rank Fusion.** Combines the two result lists using ranks only, so cosine distances and BM25 scores never need to be put on the same scale.
- **Overlapping chunks** (~1500 chars, 3 messages of overlap) keep a question and its reply together. Each chunk remembers which messages it holds, so the prompt contains every message once, in chat order.
- **Citations and refusal.** The prompt asks for `(sender, date)` after each fact and "couldn't find it" when the excerpts don't answer the question.
- **Map-reduce summary.** Long chats are summarized in parts, then merged, with a hard limit on merge rounds and prompt size so it can never loop or silently overflow the context.
- **Index caching.** The ChromaDB collection name is a hash of the chat text plus the settings, so reloading the same chat takes ~0.1 s, and changing settings rebuilds automatically.

## Known limitations

- Synonyms in Banglish are hard: "deadline" vs "last date" is still missed by both search methods.
- An 8B model sometimes misreads Banglish even when search finds the right messages.
- Command line only for now.

## Project structure

```
src/
  parser.py           WhatsApp export -> messages
  chunker.py          messages -> chunks
  llm.py              Ollama chat + embeddings
  store.py            ChromaDB index and semantic search
  keyword_search.py   BM25 keyword search
  qa.py               hybrid retrieval + question answering (CLI)
  summarizer.py       map-reduce summary (CLI)
  evaluate.py         search / answer evaluation (CLI)
tests/                pytest suite (run: pytest -q)
sample_data/          fake demo chat + its evaluation questions
```
