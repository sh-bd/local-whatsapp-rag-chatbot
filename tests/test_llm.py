from types import SimpleNamespace

import src.llm as llm


def fake_list(*names):
    return lambda: SimpleNamespace(models=[SimpleNamespace(model=n) for n in names])


def test_all_models_ready(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(llm.ollama, "list", fake_list(llm.CHAT_MODEL, "nomic-embed-text:latest"))
    assert llm.setup_problem() is None


def test_missing_model_is_named(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(llm.ollama, "list", fake_list(llm.CHAT_MODEL))
    assert "ollama pull nomic-embed-text" in llm.setup_problem()


def test_ollama_not_running(monkeypatch):
    def down():
        raise ConnectionError("refused")

    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(llm.ollama, "list", down)
    assert "Can't reach Ollama" in llm.setup_problem()


def test_remote_ollama_host_is_refused(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://203.0.113.5:11434")
    assert "another machine" in llm.setup_problem()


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

    monkeypatch.setattr(llm.ollama, "chat", fake_chat)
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

    monkeypatch.setattr(llm.ollama, "chat", fake_chat)
    pieces = llm.stream_llm("hi")
    assert next(pieces) == "a"
    pieces.close()
    assert closed == [True]
