import os

import ollama

# qwen3:8b handles Bangla/Banglish better than llama3.1:8b (tested on a real chat)
# Override with an environment variable, e.g. CHAT_MODEL=llama3.1:8b
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:8b")

# Small model that turns text into vectors (lists of 768 numbers) for search
EMBED_MODEL = "nomic-embed-text"

# num_ctx = how many tokens the model can read at once (Ollama's default is small)
# 12k leaves room for a Bangla chunk (~6k tokens) plus the prompt and a long answer
# temperature = randomness; low keeps answers factual
OPTIONS = {"num_ctx": 12288, "temperature": 0.2}


def ask_llm(prompt, system=None):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    # think=False turns off the slow "reasoning" mode of models like qwen3
    response = ollama.chat(model=CHAT_MODEL, messages=messages, options=OPTIONS, think=False)
    return response.message.content.strip()


def embed(texts, prefix):
    # nomic-embed-text expects a task prefix: "search_document" for stored text, "search_query" for questions
    # It reads at most 2048 tokens and Ollama silently ignores the rest. Our ~1500-char chunks fit,
    # but a single very long message (5000+ chars) is kept whole, so its end isn't searchable.
    inputs = [f"{prefix}: {t}" for t in texts]
    return ollama.embed(model=EMBED_MODEL, input=inputs).embeddings
