# Local WhatsApp RAG Chatbot

[![tests](https://github.com/sh-bd/local-whatsapp-rag-chatbot/actions/workflows/tests.yml/badge.svg)](https://github.com/sh-bd/local-whatsapp-rag-chatbot/actions/workflows/tests.yml)

Summarize and ask questions about your exported WhatsApp chats, **100% offline**.
Everything runs on your own machine with local models, so private conversations never leave it.

Built for real chats: iPhone and Android exports, multi-line messages, shared files, and
**code-mixed English / Bangla / Banglish** (Bangla written in English letters).

![Demo: uploading the included fake chat, asking a question and viewing the stats](docs/demo.gif)

## Features

- **Web app (Streamlit)**: upload a `.zip` or `.txt` export, then use the **Ask**, **Summary** and **Stats** tabs.
- **Chat summary**: overview, key topics, a month-by-month timeline, decisions and who said what (map-reduce over long chats).
- **Question answering (RAG)**: ask anything about the chat and get a short answer with citations like `(Tanvir, 2026-11-03)`.
- **Streaming answers**: answers and summaries appear word by word while the model writes them, in the web app and the terminal. A **Stop** button ends a long answer early and keeps what was written.
- **Hybrid search**: meaning (embeddings) + keywords (BM25), combined with Reciprocal Rank Fusion.
- **Says "I couldn't find it"** instead of guessing; clearly off-topic questions skip the model entirely.
- **Chat stats**: messages per person, per month and by hour of day, busiest day, active days.
- **Private by default**: the app only listens on `localhost`, Streamlit usage statistics are off, and both the app and the command-line tools refuse an `OLLAMA_HOST` that points to another machine or a model that runs in Ollama's cloud.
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
   stats.py:      counts per person / month / hour

   app.py (Streamlit): upload -> Ask | Summary | Stats tabs
```

## Tech stack

| Part | Choice | Why |
|---|---|---|
| LLM | `qwen3:8b` via [Ollama](https://ollama.com) | Handled Banglish clearly better than `llama3.1:8b` in testing |
| Embeddings | `nomic-embed-text` via Ollama | Small and fast, runs locally |
| Vector DB | ChromaDB (on disk) | No server needed; index is reused between runs |
| Keyword search | Hand-written BM25 | ~100 lines, no extra dependency |
| UI | Streamlit | A full web app in plain Python |
| Tests | pytest (136 tests, incl. Streamlit `AppTest`), run by GitHub Actions on every push | Ollama is faked in tests, so they run in about two seconds |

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

### Web app

```bash
streamlit run app.py
```

Open http://localhost:8501, upload the exported `.zip` (or `.txt`) in the sidebar, then:

- **Ask**: type a question; the answer is written live, cites `(sender, date)`, and *Sources* shows the exact messages used. Press *Stop* to end it early.
- **Summary**: click *Generate summary* (long chats take a few minutes; *Stop* cancels it).
- **Stats**: charts of who talks most, when, and how the chat evolved over months.

The app and the command-line tools first check that Ollama is running on this computer and that both models are downloaded and local, and say what to do if not.

### Command line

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
- **Local-only check.** Ollama's cloud models are used through the local server, so checking the host isn't enough. They are recognised by name (`:cloud`, `-cloud`) and by size: a cloud model is only a pointer of a few hundred bytes, which also catches one that was renamed. Proxy settings such as `HTTP_PROXY` are ignored too, since they could route even `localhost` requests through another machine. For extra protection, turn cloud features off in Ollama itself with `OLLAMA_NO_CLOUD=1`.
- **Map-reduce summary.** Long chats are summarized in parts, then merged, with a hard limit on merge rounds and prompt size so it can never loop or silently overflow the context.
- **One model job at a time in the UI.** Streamlit reruns the whole script on every click, which would cancel a long answer or summary. The app draws every tab first with inputs disabled, then runs the model job, then reruns once with the result, so nothing is lost or answered twice.
- **Stop button.** Streamlit ends the running script when a button is clicked. Every other input is disabled while the model works, so the one enabled Stop button ends the run on purpose; the model's stream is closed with it, so Ollama stops writing too. Streamlit can only end a run when the script draws something, so before the first word (or while the summary takes notes on one part) Stop waits for that step to finish. The answer is saved into the history while it is written, so what was written before Stop is kept. After a Stop click the stopped run can no longer change the app's saved state, so each job is taken off the to-do list *before* the model starts; cleaning up afterwards (the first version) never ran, and the next run answered the same question again.
- **Streaming without new risks.** The model's text is shown as it grows, but the image check runs on the whole text after every piece, so an image link split across two pieces (`!` then `[...]`) is still caught. Only the final summary step streams; the note-taking steps before it aren't read by the user.
- **Safe rendering.** Model output is Markdown, but images are turned into plain links (a browser would load an image URL right away, which could leak chat text), and chat messages are always shown as plain text.
- **Index caching.** The ChromaDB collection name is a hash of the chat text plus the settings, so reloading the same chat takes ~0.1 s, and changing settings rebuilds automatically.

## Project structure

```
app.py                Streamlit web app (Ask / Summary / Stats tabs)
.streamlit/config.toml  privacy settings: localhost only, no usage statistics
src/
  parser.py           WhatsApp export -> messages
  chunker.py          messages -> chunks
  llm.py              Ollama chat + embeddings
  store.py            ChromaDB index and semantic search
  keyword_search.py   BM25 keyword search
  qa.py               hybrid retrieval + question answering (CLI)
  summarizer.py       map-reduce summary (CLI)
  evaluate.py         search / answer evaluation (CLI)
  stats.py            message counts for the Stats tab
tests/                pytest suite (run: python -m pytest -q)
.github/workflows/    runs the tests on every push
docs/                 demo GIF
sample_data/          fake demo chat + its evaluation questions
```
