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
