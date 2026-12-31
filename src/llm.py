import os
import sys
from urllib.parse import urlparse

from ollama import Client

# Of four local models tested, the only one that never made up an answer (see README); needs ~8 GB of memory
# Override with an environment variable, e.g. CHAT_MODEL=gemma4:e4b-it-qat on a smaller computer
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemma4:12b-it-qat")

# Small multilingual model that turns text into vectors (lists of 1024 numbers) for search
EMBED_MODEL = "qwen3-embedding:0.6b"

# This model expects an instruction before a question; stored text needs none
QUESTION_PREFIX = "Instruct: Given a question about a chat, retrieve the messages that answer it\nQuery:"

# num_ctx = how many tokens the model can read at once (Ollama's default is small)
# 12k leaves room for a Bangla chunk (~6k tokens) plus the prompt and a long answer
# temperature = randomness; low keeps answers factual
OPTIONS = {"num_ctx": 12288, "temperature": 0.2}


# trust_env=False ignores HTTP_PROXY, which could send even "localhost" requests through another machine
client = Client(trust_env=False)


def build_messages(prompt, system=None):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def ask_llm(prompt, system=None):
    # Waits for the whole answer. think=False turns off the slow "reasoning" mode of models that have one
    response = client.chat(model=CHAT_MODEL, messages=build_messages(prompt, system), options=OPTIONS, think=False)
    return response.message.content.strip()


def stream_llm(prompt, system=None):
    # Yields the answer piece by piece (a few characters each) while the model is still writing it
    stream = client.chat(
        model=CHAT_MODEL, messages=build_messages(prompt, system), options=OPTIONS, think=False, stream=True
    )
    for part in stream:
        if part.message.content:  # the last part only says "done" and has no text
            yield part.message.content


LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


def is_local_host(host):
    # OLLAMA_HOST can look like "127.0.0.1:11434", "http://localhost:11434" or ":11434" (empty = this computer)
    if not host:
        return True
    if "://" not in host:
        host = "http://" + host  # urlparse only finds the host name after a scheme
    name = urlparse(host).hostname  # exact name, so "localhost.evil.com" is not "localhost"
    return name is None or name in LOCAL_HOSTS


# A cloud model is only a pointer of a few hundred bytes; real models are hundreds of MB
MIN_MODEL_BYTES = 1_000_000


def is_cloud_model(name, size):
    # The size also catches a cloud model that was copied to another name
    if name.strip().lower().endswith((":cloud", "-cloud")):
        return True
    return size is not None and size < MIN_MODEL_BYTES


def setup_problem():
    # Returns a message if something would stop the app from working locally, else None
    host = os.getenv("OLLAMA_HOST", "")
    if not is_local_host(host):
        return f"OLLAMA_HOST is set to `{host}`, another machine. Unset it so your chat stays on this computer."

    try:
        sizes = {m.model: m.size for m in client.list().models}
    except Exception as error:  # connection errors differ by OS, so catch them all
        return f"Can't reach Ollama ({error}). Start the Ollama app (or run `ollama serve`) and try again."

    for model in [CHAT_MODEL, EMBED_MODEL]:
        size = sizes.get(model, sizes.get(f"{model}:latest"))  # None = not downloaded
        if is_cloud_model(model, size):
            return f"Model `{model}` runs in Ollama's cloud. Choose a local model so your chat stays on this computer."
        if size is None:
            return f"Model `{model}` is missing. Download it with `ollama pull {model}` and try again."
    return None


def exit_if_not_ready():
    # Command-line tools call this first, before any chat text is sent to a model
    problem = setup_problem()
    if problem:
        sys.exit(problem)


def print_stream(pieces):
    # Terminal version of streaming: print each piece as soon as it arrives
    for piece in pieces:
        print(piece, end="", flush=True)
    print()


def embed(texts):
    # Ollama reads at most 4096 tokens here and silently ignores the rest. Our ~1500-char chunks fit,
    # but a single very long message is kept whole, so its end isn't searchable by meaning.
    return client.embed(model=EMBED_MODEL, input=texts).embeddings
