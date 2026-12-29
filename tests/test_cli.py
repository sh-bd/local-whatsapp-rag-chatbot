import pytest

import src.evaluate as evaluate
import src.llm as llm
import src.qa as qa
import src.summarizer as summarizer

CHAT = "sample_data/sample_chat.txt"

COMMANDS = [
    (qa.main, [CHAT]),
    (summarizer.main, [CHAT]),
    (evaluate.main, [CHAT, "sample_data/sample_eval.json", True]),
]


@pytest.mark.parametrize("main, args", COMMANDS, ids=["qa", "summarizer", "evaluate"])
def test_remote_host_stops_the_command_before_any_chat_is_sent(monkeypatch, main, args):
    sent = []
    monkeypatch.setenv("OLLAMA_HOST", "http://203.0.113.5:11434")
    for name in ["chat", "embed", "list"]:
        monkeypatch.setattr(llm.client, name, lambda **kwargs: sent.append(kwargs))

    with pytest.raises(SystemExit, match="another machine"):
        main(*args)
    assert sent == []
