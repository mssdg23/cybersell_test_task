from fastapi.testclient import TestClient

import main

# Neccessary for test-environment
client = TestClient(main.app)

class DummyInference:
    async def __call__(self, inp: str):
        # Always return the same single label without touching network or cache
        return  [("POSITIVE", 1.0)]

    def cache_info(self):
        class Info:
            hits = 0

        return Info()

# Tests functions itself
def test_health_endpoint_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json().get("ok") is True


def test_analyze_with_dummy_inference(monkeypatch):
    dummy = DummyInference()
    monkeypatch.setattr(main, "call_hf_inference", dummy)

    resp = client.post("/analyze", json={"text": "  I love it  "})
    assert resp.status_code == 200
    data = resp.json()

    assert data["normalized"] == "i love it"
    assert data["model"] == main.HF_MODEL
    assert isinstance(data["labels"], list) and data["labels"][0]["label"] == "POSITIVE"

def test_analyze_validation_errors():
    bad_payloads = [
        {},  
        {"text": ""},  # empty string
        {"text": None}, # None value
        {"text": "x" * 10001},  # exceeds max_length
    ]
    for payload in bad_payloads:
        resp = client.post("/analyze", json=payload)
        assert resp.status_code == 422
        assert "detail" in resp.json()
