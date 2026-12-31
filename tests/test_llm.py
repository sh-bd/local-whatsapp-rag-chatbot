import importlib
from types import SimpleNamespace

import httpx

import src.llm as llm


def fake_list(*names, size=5_000_000_000):
    return lambda: SimpleNamespace(models=[SimpleNamespace(model=n, size=size) for n in names])


def test_all_models_ready(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(llm.client, "list", fake_list(llm.CHAT_MODEL, llm.EMBED_MODEL))
    assert llm.setup_problem() is None


def test_model_name_without_a_tag_means_latest(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(llm, "EMBED_MODEL", "some-model")
    monkeypatch.setattr(llm.client, "list", fake_list(llm.CHAT_MODEL, "some-model:latest"))
    assert llm.setup_problem() is None


def test_missing_model_is_named(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(llm.client, "list", fake_list(llm.CHAT_MODEL))
    assert f"ollama pull {llm.EMBED_MODEL}" in llm.setup_problem()


def test_ollama_not_running(monkeypatch):
    def down():
        raise ConnectionError("refused")

    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(llm.client, "list", down)
    assert "Can't reach Ollama" in llm.setup_problem()


def test_remote_ollama_host_is_refused(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://203.0.113.5:11434")
    assert "another machine" in llm.setup_problem()


def test_cloud_model_is_refused_even_if_not_downloaded(monkeypatch):
    # Ollama sends these names to its cloud without a pull
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(llm.client, "list", fake_list(llm.EMBED_MODEL))
    for name in ["gemma4:cloud", "gpt-oss:120b-cloud", "gemma4:Cloud"]:
        monkeypatch.setattr(llm, "CHAT_MODEL", name)
        assert "Ollama's cloud" in llm.setup_problem(), name


def test_renamed_cloud_model_is_refused(monkeypatch):
    # After `ollama cp gemma4:cloud my-model` only the tiny size gives it away
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(llm, "CHAT_MODEL", "my-model")
    monkeypatch.setattr(llm.client, "list", fake_list("my-model:latest", size=312))
    assert "Ollama's cloud" in llm.setup_problem()


def test_local_host_check():
    for host in ["", ":11434", "127.0.0.1:11434", "http://localhost:11434", "0.0.0.0", "[::1]:11434"]:
        assert llm.is_local_host(host), host
    for host in ["localhost.evil.com", "127.0.0.1.evil.com:11434", "http://localhost@evil.com", "http://evil.com/localhost"]:
        assert not llm.is_local_host(host), host


def test_stream_llm_yields_text_pieces(monkeypatch):
    seen = {}

    def fake_chat(**kwargs):
        seen.update(kwargs)
        parts = ["Hel", "lo", ""]  # the last part has no text, like Ollama's final "done" part
        return iter([SimpleNamespace(message=SimpleNamespace(content=p)) for p in parts])

    monkeypatch.setattr(llm.client, "chat", fake_chat)
    assert list(llm.stream_llm("hi", "be short")) == ["Hel", "lo"]
    assert seen["stream"] is True
    assert seen["think"] is False
    assert seen["messages"][0] == {"role": "system", "content": "be short"}


def test_stopping_the_stream_closes_the_connection(monkeypatch):
    # When the app stops reading (Stop button), the Ollama request must be closed so the model stops
    closed = []

    def fake_chat(**kwargs):
        def parts():
            try:
                for p in ["a", "b", "c"]:
                    yield SimpleNamespace(message=SimpleNamespace(content=p))
            finally:
                closed.append(True)  # like ollama's "with client.stream(...)" ending

        return parts()

    monkeypatch.setattr(llm.client, "chat", fake_chat)
    pieces = llm.stream_llm("hi")
    assert next(pieces) == "a"
    pieces.close()
    assert closed == [True]


def test_proxy_settings_are_ignored(monkeypatch):
    # With HTTP_PROXY set, a client that follows it would send localhost requests to the proxy
    monkeypatch.setenv("HTTP_PROXY", "http://203.0.113.9:3128")
    fresh = importlib.reload(llm)
    transport = fresh.client._client._transport_for_url(httpx.URL("http://127.0.0.1:11434/api/chat"))
    assert transport is fresh.client._client._transport
