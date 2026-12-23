from types import SimpleNamespace

from gsinspect.vlm import DeepSeekVLM


def _response(content: str):
    usage = SimpleNamespace(
        prompt_tokens=10, completion_tokens=5, total_tokens=15,
        model_dump=lambda **kwargs: {"prompt_tokens": 10,
                                     "completion_tokens": 5,
                                     "total_tokens": 15})
    message = SimpleNamespace(content=content, reasoning_content=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], model="deepseek-flash",
                           usage=usage, id="req", created=1)


class FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        content = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        return _response(content)


def _cfg(cache_dir, cache=True):
    return {
        "model": "deepseek-flash",
        "base_url": "https://example.invalid",
        "api_key_env": "DEEPSEEK_API_KEY",
        "temperature": 0.0,
        "timeout_s": 5.0,
        "max_retries": 0,
        "max_reparse_attempts": 1,
        "json_mode": True,
        "cache": cache,
        "cache_dir": str(cache_dir),
    }


def test_cache_hit_avoids_second_request(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    vlm = DeepSeekVLM(_cfg(tmp_path / "cache"),
                      call_log_dir=tmp_path / "logs")
    fake = FakeCompletions(['{"ok": true}'])
    vlm.client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    messages = [{"role": "user", "content": "hi"}]

    first = vlm.chat(messages, schema={"type": "object"}, meta="unit")
    assert fake.calls == 1
    assert first.cached is False
    assert first.data == {"ok": True}

    second = vlm.chat(messages, schema={"type": "object"}, meta="unit")
    assert fake.calls == 1
    assert second.cached is True
    assert second.data == {"ok": True}

    logs = list((tmp_path / "logs").iterdir())
    assert len(logs) == 1
    assert (logs[0] / "request.json").exists()
    assert (logs[0] / "response.json").exists()


def test_no_cache_forces_second_request(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    vlm = DeepSeekVLM(_cfg(tmp_path / "cache", cache=False),
                      call_log_dir=tmp_path / "logs")
    fake = FakeCompletions(['{"ok": true}'])
    vlm.client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    messages = [{"role": "user", "content": "hi"}]
    vlm.chat(messages, schema={"type": "object"}, meta="unit")
    vlm.chat(messages, schema={"type": "object"}, meta="unit")
    assert fake.calls == 2


def test_json_repair_issues_second_request(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    vlm = DeepSeekVLM(_cfg(tmp_path / "cache"),
                      call_log_dir=tmp_path / "logs")
    fake = FakeCompletions(["this is not JSON", '{"ok": true}'])
    vlm.client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    response = vlm.chat([{"role": "user", "content": "hi"}],
                        schema={"type": "object"}, meta="unit")
    assert fake.calls == 2
    assert response.data == {"ok": True}
    assert response.n_requests == 2
    assert response.usage["prompt_tokens"] == 20
