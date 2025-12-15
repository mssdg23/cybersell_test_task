import pytest
import respx
import httpx
from httpx import Response
from main import app, HF_MODEL

pytestmark = pytest.mark.asyncio

def _hf_url():
    return f"https://api-inference.huggingface.co/models/{HF_MODEL}"

async def _client():
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")

async def test_analyze_success_and_cache():
    with respx.mock(assert_all_called=True) as rsps:
        rsps.post(_hf_url()).mock(
            return_value=Response(
                200,
                json=[{"label": "POSITIVE", "score": 0.99}, {"label": "NEGATIVE", "score": 0.01}],
            )
        )

        client = await _client()
        try:
            r1 = await client.post("/analyze", json={"text": " I LOVE   this product! "})
            assert r1.status_code == 200
            j1 = r1.json()
            assert j1["cached"] is False
            assert j1["normalized"] == "i love this product!"
            assert len(j1["labels"]) >= 1

            r2 = await client.post("/analyze", json={"text": "i love this product!"})
            assert r2.status_code == 200
            j2 = r2.json()
            assert j2["cached"] is True
        finally:
            await client.aclose()

async def test_analyze_upstream_timeout_returns_504():
    with respx.mock(assert_all_called=True) as rsps:
        rsps.post(_hf_url()).mock(side_effect=httpx.ReadTimeout("timeout"))

        client = await _client()
        try:
            r = await client.post("/analyze", json={"text": "hello"})
            assert r.status_code == 504
            j = r.json()
            assert "timed out" in (j.get("detail") or "").lower()
        finally:
            await client.aclose()