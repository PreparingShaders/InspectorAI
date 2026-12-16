import llm_service


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def test_fetch_dynamic_models_uses_only_api_free_models(monkeypatch):
    llm_service.model_health._blocked_until.clear()
    payload = {"data": [
        {"id": "paid/model", "pricing": {"prompt": "0.001", "completion": "0.002"}},
        {"id": "free/model-a:free", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "free/model-b:free", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "openrouter/free", "pricing": {"prompt": "0", "completion": "0"}},
    ]}
    monkeypatch.setattr(llm_service.requests, "get", lambda *a, **k: FakeResponse(200, payload))
    result = llm_service.fetch_dynamic_models()
    assert result == ["free/model-a:free", "free/model-b:free"]


def test_update_mappings_keeps_old_list_on_api_failure(monkeypatch):
    llm_service.model_health._blocked_until.clear()
    payload = {"data": [
        {"id": "free/one:free", "pricing": {"prompt": "0", "completion": "0"}},
    ]}
    monkeypatch.setattr(llm_service.requests, "get", lambda *a, **k: FakeResponse(200, payload))
    llm_service.update_model_mappings()
    assert llm_service.current_free_or_models == ["free/one:free"]

    import requests
    def fail(*a, **k):
        raise requests.exceptions.ConnectionError("no net")
    monkeypatch.setattr(llm_service.requests, "get", fail)
    llm_service.update_model_mappings()
    assert llm_service.current_free_or_models == ["free/one:free"]
