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
- **Hybrid search**: meaning (multilingual embeddings) + keywords (BM25) + dates named in the question ("22 September", "৯ অক্টোবর"), combined with Reciprocal Rank Fusion.
- **Says "I couldn't find it"** when the excerpts don't hold the answer; if the search finds nothing related, the model isn't asked at all. A plain "hi" gets a greeting back, not a search.
- **Chat stats**: messages per person, per month and by hour of day, busiest day, active days.
- **Private by default**: the app only listens on `localhost`, Streamlit usage statistics are off, and both the app and the command-line tools refuse an `OLLAMA_HOST` that points to another machine or a model that runs in Ollama's cloud.
- **Evaluation**: 63 questions of six kinds compare embedding, keyword and hybrid search, and check the model's answers.
- **Robust parser**: `.zip` or `.txt` exports, DD/MM and MM/DD dates, 12h/24h times, hidden Unicode marks, system messages, media placeholders, deleted messages.

## How it works

```
WhatsApp export (.zip / .txt)
        |
   parser.py ............ messages: (time, sender, text)
        |
   chunker.py ........... small overlapping chunks (for search) / large chunks (for summaries)
        |
        +--> store.py ........... qwen3-embedding vectors in ChromaDB    (search by meaning)
        +--> keyword_search.py .. BM25 index                             (search by keywords)
        +--> date_search.py ..... messages sent on the day in question   (search by date)
                    |
              qa.py: Reciprocal Rank Fusion -> top 5 chunks -> gemma4:12b -> answer + sources

   summarizer.py: notes per chunk (map) -> merge notes (reduce) -> final structured summary
   stats.py:      counts per person / month / hour

   app.py (Streamlit): upload -> Ask | Summary | Stats tabs
```

## Tech stack

| Part | Choice | Why |
|---|---|---|
| LLM | `gemma4:12b-it-qat` via [Ollama](https://ollama.com) | Of four local models tested, the only one that never made up an answer |
| Embeddings | `qwen3-embedding:0.6b` via Ollama | Best of six local models tested on mixed English, Banglish and Bangla |
| Vector DB | ChromaDB (on disk) | No server needed; index is reused between runs |
| Keyword search | Hand-written BM25 | ~100 lines, no extra dependency |
| UI | Streamlit | A full web app in plain Python |
| Tests | pytest (233 tests, incl. Streamlit `AppTest`), run by GitHub Actions on every push | Ollama is faked in tests, so they run in seconds |

No LangChain on purpose: the RAG pipeline is plain Python, so every step is visible and explainable.

## Setup

Requires Python 3.11+ and [Ollama](https://ollama.com/download).

```bash
ollama pull gemma4:12b-it-qat   # both models together need about 9 GB of free memory
ollama pull qwen3-embedding:0.6b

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

On a computer with less memory, use the smaller model: `ollama pull gemma4:e4b-it-qat`, then start any command with `CHAT_MODEL=gemma4:e4b-it-qat`, e.g. `CHAT_MODEL=gemma4:e4b-it-qat streamlit run app.py`.

### Delete stored chats

The search index, which includes the chat's text, is kept unencrypted in `chroma_db/` (git-ignored) and stays there after the app closes. To remove every indexed chat, stop the app and delete the folder:

```bash
rm -rf chroma_db
```

The index is built again the next time you open a chat.

## Evaluation

`sample_data/group_chat.txt` is a fictional 355-message group chat that mixes English, Banglish and Bangla, with many similar prices, dates and changed plans. Three question sets go with it:

- `group_eval.json`: 30 questions, used while developing (for example, to choose the embedding model).
- `group_eval_not_in_chat.json`: 15 trap questions the chat can't answer, though it has something similar (another hospital, another rent). Used with the main set to choose the language model.
- `group_eval_heldout.json`: 18 different questions about the same chat, kept aside and only used to check final results.

The main and held-out sets cover six kinds of question: exact words, other words for the same thing, Banglish, Bangla, dates, and questions the chat can't answer. The questions were written before any score was seen; the lists of accepted answer words were widened once after a review (for example, "11" or "eleven"), and "does not state" was later added to the accepted ways of saying "not in the chat".

```json
{"type": "synonym", "question": "How much did the vehicle for moving Sabbir's furniture cost?", "evidence": "pickup van thik korlam. 2800 nibe", "answer": ["2800"]}
```

`evidence` is text from the message that holds the answer, and `answer` lists words a correct answer must contain (`"roof|rooftop"` accepts either).

```bash
python -m src.evaluate sample_data/group_chat.txt sample_data/group_eval.json            # search only, seconds
python -m src.evaluate sample_data/group_chat.txt sample_data/group_eval.json --answers  # also checks answers, minutes
```

### Search

**Hit@5**: how often the right message is in the 5 chunks given to the model. **MRR@5**: how high it ranks (1 for first place, 1/2 for second, ... 0 if missing), averaged. The chat has only 17 chunks, so picking 5 at random already scores about 35% Hit@5.

| Hit@5 / MRR@5 | Embeddings only | Keywords only (BM25) | Both | Both + dates (used by the app) |
|---|---|---|---|---|
| Main set (25 questions) | 100% / 0.80 | 76% / 0.62 | 92% / 0.77 | **100% / 0.85** |
| Held-out set (15) | 87% / 0.56 | 60% / 0.41 | 87% / 0.61 | **100% / 0.71** |
| Private real chat (10) | 90% / 0.62 | 80% / 0.68 | 90% / 0.70 | **90% / 0.70** |

The first version of the search used `nomic-embed-text` and no dates. The evaluation showed it was weakest on Bangla and date questions, which led to the two changes:

| App search, Hit@5 / MRR@5 | First version | New embedding model | + dates |
|---|---|---|---|
| Main set | 80% / 0.63 | 92% / 0.77 | **100% / 0.85** |
| Held-out set | 73% / 0.49 | 87% / 0.61 | **100% / 0.71** |
| Private real chat | 90% / 0.70 | 90% / 0.70 | 90% / 0.70 |

The private chat's questions name no dates, and its score did not change. A score of 100% on a chat of 17 chunks doesn't mean search never misses; longer chats are harder.

### Answers

Four local models answered the main set and the not-in-chat set, 45 questions, three times each (temperature 0.2, same prompt and search results):

| Model | Main set (30 × 3) | Not-in-chat set (15 × 3) | All | Memory |
|---|---|---|---|---|
| **`gemma4:12b-it-qat`** (used by the app) | 87/90 | **45/45** | **132/135** | 8.0 GB |
| `qwen3.5:9b` | **89/90** | 41/45 | 130/135 | 6.0 GB |
| `gemma4:e4b-it-qat` | 83/90 | 42/45 | 125/135 | 3.3 GB |
| `qwen3:8b` (used before) | 75/90 | 30/45 | 105/135 | 6.9 GB |

The search had found the right message for every question, so the differences come from the models. The first two are close; `gemma4:12b-it-qat` was chosen because it never made up an answer to a question the chat can't answer. The memory is for the language model alone; the search model takes another 1.2 GB.

The held-out questions were then asked once, with the chosen model:

| | Exact | Synonym | Banglish | Bangla | Date | Not in chat | All | With `qwen3:8b` | First version |
|---|---|---|---|---|---|---|---|---|---|
| Held-out set | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | **17/18** | 11/18 | 9/18 |

Each kind has only 3 questions, so the columns show where to look, not exact rates. In the one failure, the model had the message saying where the lost sunglasses were found, but said it couldn't find it.

## Design decisions

- **Hybrid search.** Embeddings find messages with the same meaning in other words or another language, but can miss exact names and numbers. BM25 finds exact rare words, but only if the question uses the same ones. Words that appear in most chunks (like the participants' names) are ignored, and a small stemmer matches "papers" with "paper".
- **Embedding model.** Six local models were compared on the main question set and a private real chat. On its own, `qwen3-embedding:0.6b` found the right message most often on the main set (25 of 25) and tied for first on the private chat (9 of 10).
- **A better model instead of a longer prompt.** A prompt that made the model copy the message before answering was tested on the same 45 questions. It lowered the score of three of the four models (`qwen3:8b` from 105 to 95 of 135) and gained the chosen model only 3 of 135 answers, all to one question. That wasn't worth a more complicated answer format, so the simple prompt stayed.
- **Dates.** Embeddings and keywords are both poor at "What happened on 9 October?". When a question names a day and month in English, Banglish or Bangla, the chunks from that day become a third ranking. It raises them but doesn't hide the rest, because a question about 21 August may be answered in a message from the 20th.
- **Reciprocal Rank Fusion.** Combines the rankings using positions only, so cosine distances and BM25 scores never need to be put on the same scale.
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
  date_search.py      finds a date in the question and that day's chunks
  qa.py               hybrid retrieval + question answering (CLI)
  summarizer.py       map-reduce summary (CLI)
  evaluate.py         search / answer evaluation (CLI)
  stats.py            message counts for the Stats tab
tests/                pytest suite (run: python -m pytest -q)
.github/workflows/    runs the tests on every push
docs/                 demo GIF
sample_data/          fake chats + their evaluation questions
```
